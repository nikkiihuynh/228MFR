"""Generate lower-face composites from aligned 112×112 portraits.

Put each person's images in a separate top-level folder under the dataset root.
Example: python mf2m_composite.py faces 3 --seed 42
Install dependencies: python -m pip install Pillow numpy scipy mediapipe
Save Google's face_landmarker.task model beside this script before running it.

Implements the landmark-based compositing step from Zhu et al., Masked Faces
with Faced Masks (https://arxiv.org/pdf/2201.06427).
Donors must have similar cheek color, lighting, and mouth expression, and an
estimated facing direction within 20 degrees of the source. A source can have
fewer than n_mf2m matches.
The edge is blended inward over roughly six pixels of the 112×112 crop.
"""

import argparse
import csv
import random
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageOps
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import Delaunay, QhullError, cKDTree


IMAGE_SIZE = (112, 112)
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/1/face_landmarker.task"
)

# Close the outline across the nose tip, then follow the face oval from one
# cheek down the jaw, around the chin, and back up to the other cheek.
# These are landmark IDs in the MediaPipe face mesh, independent of crop size.
LOWER_FACE_LANDMARKS = [
    93, 1, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152,
    148, 176, 149, 150, 136, 172, 58, 132,
]
FACE_MESH_SIZE = 468  # The additional iris landmarks are outside the mask.
MAX_POSE_DIFFERENCE_DEGREES = 20
FEATHER_WIDTH = 6
MAX_COLOR_SHIFT = 28  # Limit the correction in each 8-bit RGB channel.

# Measure the inner lip gap as a fraction of the distance between the mouth
# corners. Compare the smile on each side separately to account for smirks.
MOUTH_CORNER_IDS = [61, 291]
INNER_LIP_CENTER_IDS = [13, 14]
MOUTH_BLENDSHAPES = ("mouthSmileLeft", "mouthSmileRight", "mouthPucker", "mouthFunnel")
# First limit is a difference in lip-gap fractions. Each remaining limit is
# a difference in the corresponding MediaPipe blendshape score (0 to 1).
MOUTH_EXPRESSION_LIMITS = np.array([0.08, 0.30, 0.30, 0.25, 0.25])

# Sample small patches on each cheek, away from the eyes, lips, and jaw edge.
CHEEK_SAMPLE_IDS = ((50, 101, 118), (280, 330, 347))
MAX_CHEEK_CHROMA_DIFFERENCE = 9.0
MAX_CHEEK_LIGHTNESS_DIFFERENCE = 10.0
MAX_SIDE_LIGHTING_DIFFERENCE = 8.0


@dataclass(frozen=True)
class PortraitGeometry:
    """Landmarks and the pose, expression, and color measurements for pairing."""

    landmarks: np.ndarray
    facing_direction: np.ndarray
    mouth_expression: np.ndarray
    cheek_appearance: np.ndarray


@dataclass(frozen=True)
class LowerFaceWarp:
    """Source pixels, their triangle's landmark IDs, and their triangle weights."""

    pixels_xy: np.ndarray
    landmark_ids: np.ndarray
    weights: np.ndarray


def measure_cheek_appearance(
    portrait: Image.Image, landmarks: np.ndarray, rgb_to_lab: ImageCms.ImageCmsTransform
) -> np.ndarray | None:
    """Return mean cheek L*, a*, b* and signed left-minus-right L*."""
    cheek_centers = landmarks[np.array(CHEEK_SAMPLE_IDS)]
    if not np.isfinite(cheek_centers).all():
        return None

    # In Pillow's array representation, L* is scaled to 0–255 while a* and b*
    # are signed bytes exposed as uint8. Restore CIELAB units before comparing.
    encoded = np.asarray(ImageCms.applyTransform(portrait, rgb_to_lab))
    lab = encoded.astype(float)
    lab[:, :, 0] *= 100 / 255
    lab[:, :, 1:] = encoded[:, :, 1:].view(np.int8)

    # Small disks sample multiple pixels without reaching into nearby features.
    offset_y, offset_x = np.mgrid[-2:3, -2:3]
    disk = offset_x**2 + offset_y**2 <= 5
    offsets = np.column_stack((offset_x[disk], offset_y[disk]))
    width, height = portrait.size
    cheek_colors = []
    for centers in cheek_centers:
        coordinates = centers.round().astype(int)[:, None, :] + offsets
        x, y = coordinates.reshape(-1, 2).T
        valid = (x >= 0) & (x < width) & (y >= 0) & (y < height)
        if np.count_nonzero(valid) < 8:
            return None
        cheek_colors.append(np.median(lab[y[valid], x[valid]], axis=0))

    left, right = cheek_colors
    return np.append((left + right) / 2, left[0] - right[0])


def detect_geometry(paths: list[Path]) -> dict[Path, PortraitGeometry]:
    """Measure landmarks, head direction, expression, and cheek appearance."""
    model = Path(__file__).resolve().with_name("face_landmarker.task")
    if not model.is_file():
        raise ValueError(f"Download {MODEL_URL} and save it as {model}")
    try:
        import mediapipe as mp
    except ImportError as error:
        raise ValueError("Install MediaPipe with: python -m pip install mediapipe") from error

    options = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(model)),
        running_mode=mp.tasks.vision.RunningMode.IMAGE,
        num_faces=2,
        output_face_blendshapes=True,
        output_facial_transformation_matrixes=True,
    )
    rgb_to_lab = ImageCms.buildTransform(
        ImageCms.createProfile("sRGB"), ImageCms.createProfile("LAB"), "RGB", "LAB"
    )
    geometry = {}
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for path in paths:
            portrait = load_portrait(path)
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(portrait))
            detection = detector.detect(image)
            faces = detection.face_landmarks
            if len(faces) != 1:
                print(f"Skipping {path}. Expected one face, detected {len(faces)}.", file=sys.stderr)
                continue

            # The third column maps the canonical face's forward axis into
            # the detected head pose. Normalizing removes any scale factor.
            if not detection.facial_transformation_matrixes:
                print(f"Skipping {path}. No head pose could be estimated.", file=sys.stderr)
                continue
            direction = np.asarray(detection.facial_transformation_matrixes[0], dtype=float)[:3, 2]
            length = np.linalg.norm(direction)
            if not np.isfinite(length) or length == 0:
                print(f"Skipping {path}. The head pose estimate is invalid.", file=sys.stderr)
                continue

            # MediaPipe returns relative (x, y) coordinates. Keep subpixel
            # precision so that nearby landmarks stay distinct during the warp.
            points = np.array([(point.x, point.y) for point in faces[0][:FACE_MESH_SIZE]])
            points *= np.array(portrait.size)

            mouth_width = np.linalg.norm(points[MOUTH_CORNER_IDS[0]] - points[MOUTH_CORNER_IDS[1]])
            if not detection.face_blendshapes or not np.isfinite(mouth_width) or mouth_width == 0:
                print(f"Skipping {path}. No mouth expression could be estimated.", file=sys.stderr)
                continue
            upper_lip, lower_lip = points[INNER_LIP_CENTER_IDS]
            lip_gap = np.linalg.norm(upper_lip - lower_lip) / mouth_width
            scores = {item.category_name: item.score for item in detection.face_blendshapes[0]}
            expression = np.array([lip_gap, *(scores.get(name, np.nan) for name in MOUTH_BLENDSHAPES)])
            if not np.isfinite(expression).all():
                print(f"Skipping {path}. The mouth expression estimate is invalid.", file=sys.stderr)
                continue

            appearance = measure_cheek_appearance(portrait, points, rgb_to_lab)
            if appearance is None:
                print(f"Skipping {path}. Too little visible cheek area to compare color.", file=sys.stderr)
                continue
            geometry[path] = PortraitGeometry(points, direction / length, expression, appearance)
    return geometry


def prepare_warp(source_landmarks: np.ndarray) -> LowerFaceWarp:
    """Build a Delaunay mesh on the source and locate each lower-face pixel."""
    # Removing coincident points keeps triangulation well defined. Retain the
    # original IDs so a source triangle uses the same three IDs in every donor.
    points, landmark_ids = np.unique(source_landmarks, axis=0, return_index=True)
    mesh = Delaunay(points)

    mask = Image.new("L", IMAGE_SIZE)
    outline = source_landmarks[LOWER_FACE_LANDMARKS].round().astype(int)
    ImageDraw.Draw(mask).polygon([tuple(point) for point in outline], fill=255)
    rows, columns = np.nonzero(np.asarray(mask))
    pixels_xy = np.column_stack((columns, rows))
    triangles = mesh.find_simplex(pixels_xy)

    # Mask rasterization can include boundary pixels beyond the triangulated
    # face. Retain their original source color by leaving them out of the map.
    covered = triangles >= 0
    if not np.any(covered):
        raise ValueError("No lower-face pixels are covered by the landmark mesh.")
    pixels_xy = pixels_xy[covered]
    triangles = triangles[covered]
    transforms = mesh.transform[triangles]

    # Barycentric weights express a pixel as a weighted sum of its triangle's
    # vertices. Using the same weights on donor vertices gives the inverse
    # affine warp. Each output pixel is filled once, including triangle seams.
    offsets = pixels_xy - transforms[:, 2]
    first_two_weights = (transforms[:, :2] @ offsets[:, :, None]).squeeze(axis=2)
    last_weight = 1 - first_two_weights.sum(axis=1, keepdims=True)
    weights = np.concatenate((first_two_weights, last_weight), axis=1)
    return LowerFaceWarp(pixels_xy, landmark_ids[mesh.simplices[triangles]], weights)


def composite_lower_face(
    source: Image.Image, donor: Image.Image, donor_landmarks: np.ndarray, warp: LowerFaceWarp
) -> Image.Image:
    """Warp the donor into place and blend inward from the mask boundary."""
    donor_triangles = donor_landmarks[warp.landmark_ids]
    donor_xy = (donor_triangles * warp.weights[:, :, None]).sum(axis=1)
    donor_x, donor_y = donor_xy.T
    width, height = donor.size

    # If a landmark extends outside the donor crop, preserve the source where
    # the mapped donor coordinates cannot be sampled.
    valid = (donor_x >= 0) & (donor_x <= width - 1) & (donor_y >= 0) & (donor_y <= height - 1)
    sample_points = np.stack((donor_y[valid], donor_x[valid]))
    donor_rgb = np.asarray(donor)
    sampled_rgb = np.column_stack([
        map_coordinates(channel, sample_points, order=1)
        for channel in np.moveaxis(donor_rgb, -1, 0)
    ])
    result = np.array(source)
    columns, rows = warp.pixels_xy[valid].T
    coverage = np.zeros(result.shape[:2], dtype=bool)
    coverage[rows, columns] = True

    # Measure distance from the actual donor coverage, including any gaps at
    # the edge of its crop. Padding also fades the patch at the image border.
    distance = distance_transform_edt(np.pad(coverage, 1))[1:-1, 1:-1][rows, columns]
    ramp = np.clip((distance - 0.5) / FEATHER_WIDTH, 0, 1)
    alpha = (ramp * ramp * (3 - 2 * ramp))[:, None]

    # Estimate a modest color shift from the seam band. The median limits the
    # influence of individual features that differ between source and donor.
    source_rgb = result[rows, columns].astype(float)
    seam = (distance >= 2) & (distance <= FEATHER_WIDTH)
    if np.any(seam):
        shift = np.median(source_rgb[seam] - sampled_rgb[seam], axis=0)
        sampled_rgb = np.clip(sampled_rgb + np.clip(shift, -MAX_COLOR_SHIFT, MAX_COLOR_SHIFT), 0, 255)

    blended = (1 - alpha) * source_rgb + alpha * sampled_rgb
    result[rows, columns] = np.rint(blended).astype(np.uint8)
    return Image.fromarray(result)


def load_portrait(path: Path) -> Image.Image:
    """Decode a portrait in its displayed orientation and check the crop size."""
    try:
        with Image.open(path) as image:
            upright = ImageOps.exif_transpose(image)
            if upright.size != IMAGE_SIZE:
                width, height = upright.size
                raise ValueError(f"Expected 112×112 pixels, got {width}×{height}: {path}")
            return upright.convert("RGB")
    except OSError as error:
        raise ValueError(f"Could not read portrait {path}: {error}") from error


def generate_composites(
    dataset: Path, n_mf2m: int, output_dir: Path, *, seed: int | None = None
) -> int:
    """Save up to n_mf2m composites per portrait and return the total saved."""
    if n_mf2m < 0:
        raise ValueError("n_mf2m must be zero or greater.")

    dataset = dataset.resolve()
    output_dir = output_dir.resolve()
    if not dataset.is_dir():
        raise ValueError(f"Dataset directory does not exist: {dataset}")
    if output_dir.is_relative_to(dataset):
        raise ValueError("Choose an output directory outside the dataset.")
    if output_dir.exists():
        raise ValueError(f"Choose a new output directory: {output_dir}")

    # Keep each identity's images together so every photo of the source person
    # can be excluded from sampling as one contiguous block.
    identity_groups: list[list[Path]] = []
    for identity_dir in sorted(path for path in dataset.iterdir() if path.is_dir()):
        images = sorted(
            path for path in identity_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
        )
        if images:
            identity_groups.append(images)
    if not identity_groups:
        raise ValueError("No supported images found inside the dataset's identity folders.")

    # Filter before sampling so images without one detected face cannot take
    # up a donor slot. Skip detection entirely when no pairs can be requested.
    geometry = {}
    if n_mf2m > 0 and len(identity_groups) > 1:
        geometry = detect_geometry([path for images in identity_groups for path in images])
        if not geometry:
            raise ValueError("No single-face portraits with usable pose, expression, and cheek color were found.")

    portraits: list[Path] = []
    identity_blocks: list[tuple[int, int]] = []
    for images in identity_groups:
        start = len(portraits)
        portraits.extend(path for path in images if path in geometry)
        if len(portraits) > start:
            identity_blocks.append((start, len(portraits)))

    # Index unit vectors by Euclidean distance. The chord length on the unit
    # sphere is 2 × sin(angle / 2), so a radius query enforces the angle limit.
    directions = np.array([geometry[path].facing_direction for path in portraits]).reshape(-1, 3)
    expressions = np.array([geometry[path].mouth_expression for path in portraits])
    appearances = np.array([geometry[path].cheek_appearance for path in portraits])
    pose_index = cKDTree(directions)
    # Allow for floating-point roundoff for poses right at the cutoff.
    pose_radius = 2 * np.sin(np.deg2rad(MAX_POSE_DIFFERENCE_DEGREES) / 2) + 1e-12
    rng = random.Random(seed)
    total_saved = 0

    # Build the whole run in a temporary sibling directory. A bad input image
    # or a write failure leaves no partially generated output dataset.
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".mf2m-", dir=output_dir.parent) as temporary:
        staging_dir = Path(temporary) / "results"
        staging_dir.mkdir()
        with (staging_dir / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
            manifest = csv.writer(file)
            manifest.writerow(["output", "source", "donor", "source_identity", "donor_identity"])

            for start, stop in identity_blocks:
                for source_index in range(start, stop):
                    nearby = pose_index.query_ball_point(directions[source_index], pose_radius, return_sorted=True)
                    other_identities = np.array(nearby, dtype=int)
                    other_identities = other_identities[(other_identities < start) | (other_identities >= stop)]
                    differences = np.abs(expressions[other_identities] - expressions[source_index])
                    # Require every feature to match. A similar smile cannot
                    # compensate for a large difference in how far the lips part.
                    matches = np.all(differences <= MOUTH_EXPRESSION_LIMITS + 1e-12, axis=1)
                    expression_matches = other_identities[matches]

                    # Compare the observed color independently from mean
                    # brightness and which side of the face is more brightly lit.
                    appearance_delta = appearances[expression_matches] - appearances[source_index]
                    lightness_delta = np.abs(appearance_delta[:, 0])
                    chroma_delta = np.linalg.norm(appearance_delta[:, 1:3], axis=1)
                    side_lighting_delta = np.abs(appearance_delta[:, 3])
                    appearance_matches = (
                        (lightness_delta <= MAX_CHEEK_LIGHTNESS_DIFFERENCE)
                        & (chroma_delta <= MAX_CHEEK_CHROMA_DIFFERENCE)
                        & (side_lighting_delta <= MAX_SIDE_LIGHTING_DIFFERENCE)
                    )
                    eligible = expression_matches[appearance_matches].tolist()
                    if not eligible:
                        continue

                    # Draw distinct images from other identities, using fewer
                    # masks when there are too few matches across all filters.
                    donor_indices = rng.sample(eligible, min(n_mf2m, len(eligible)))
                    source_path = portraits[source_index]
                    source_relative = source_path.relative_to(dataset)
                    source = load_portrait(source_path)
                    try:
                        warp = prepare_warp(geometry[source_path].landmarks)
                    except (QhullError, ValueError) as error:
                        raise ValueError(f"Could not build a lower-face mesh for {source_path}: {error}") from error
                    (staging_dir / source_relative).mkdir(parents=True)

                    for number, donor_index in enumerate(donor_indices, start=1):
                        donor_path = portraits[donor_index]
                        donor_relative = donor_path.relative_to(dataset)
                        result = composite_lower_face(
                            source, load_portrait(donor_path), geometry[donor_path].landmarks, warp
                        )
                        output_relative = source_relative / f"mask_{number:04d}.png"
                        result.save(staging_dir / output_relative)
                        manifest.writerow([
                            output_relative.as_posix(),
                            source_relative.as_posix(),
                            donor_relative.as_posix(),
                            source_relative.parts[0],
                            donor_relative.parts[0],
                        ])
                        total_saved += 1

        if output_dir.exists():
            raise ValueError(f"Output directory appeared during generation: {output_dir}")
        staging_dir.rename(output_dir)

    return total_saved


def main() -> None:
    """Parse command-line arguments and report the results of the run."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("dataset", type=Path, help="Image root with one folder per identity")
    parser.add_argument("n_mf2m", type=int, help="Maximum number of donor images per source")
    parser.add_argument(
        "--output", type=Path, default=Path("mf2m_output"),
        help="New output directory outside the dataset (default: ./mf2m_output)",
    )
    parser.add_argument("--seed", type=int, help="Optional seed for repeatable donor sampling")
    args = parser.parse_args()

    try:
        count = generate_composites(args.dataset, args.n_mf2m, args.output, seed=args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved {count} composites and a manifest to {args.output.resolve()}")


if __name__ == "__main__":
    main()
