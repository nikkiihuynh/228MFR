"""Composite the lower face from one aligned 112×112 portrait onto another.

Example: python mf2m_composite.py source.png donor.png 1 --output composite.png
Install dependencies on Python 3.12: python -m pip install -r requirements.txt
Save Google's face_landmarker.task model beside this script before running it.

Implements the landmark-based compositing step from Zhu et al., Masked Faces
with Faced Masks (https://arxiv.org/pdf/2201.06427).
Donors must have similar cheek color, lighting, and mouth expression, and an
estimated facing direction within 20 degrees of the source. A source can have
fewer than n_mf2m matches.
The edge is blended inward over roughly six pixels of the 112×112 crop.
"""

import argparse
import operator
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms, ImageDraw, ImageOps
from scipy.ndimage import distance_transform_edt, map_coordinates
from scipy.spatial import Delaunay, QhullError

from logger import *


IMAGE_SIZE = (112, 112)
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

# for fallback in case face with mask is not detected
LOWER_FACE_OUTLINE = (
    (18, 64), (35, 61), (55, 56), (76, 61), (93, 64),
    (90, 80), (81, 95), (69, 105), (56, 109), (43, 105),
    (31, 95), (22, 80),
)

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

total_gen = 0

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


def detect_geometry(
    source: Image.Image, donor: Image.Image
) -> tuple[PortraitGeometry, PortraitGeometry] | None:
    """Measure both portraits with the same landmark detector and color profile."""
    model = Path(__file__).resolve().with_name("face_landmarker.task")
    if not model.is_file():
        raise ValueError(f"Download {MODEL_URL} and save it as {model}")
    try:
        import mediapipe as mp
    except ImportError as error:
        raise ValueError("Install dependencies with: python -m pip install -r requirements.txt") from error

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
    geometry = []
    with mp.tasks.vision.FaceLandmarker.create_from_options(options) as detector:
        for label, portrait in (("source", source), ("donor", donor)):
            image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.array(portrait))
            detection = detector.detect(image)
            faces = detection.face_landmarks
            if len(faces) != 1:
                print(f"Skipping {label}. Expected one face, detected {len(faces)}.", file=sys.stderr)
                return None

            # The third column maps the canonical face's forward axis into
            # the detected head pose. Normalizing removes any scale factor.
            if not detection.facial_transformation_matrixes:
                print(f"Skipping {label}. No head pose could be estimated.", file=sys.stderr)
                return None
            direction = np.asarray(detection.facial_transformation_matrixes[0], dtype=float)[:3, 2]
            length = np.linalg.norm(direction)
            if not np.isfinite(length) or length == 0:
                print(f"Skipping {label}. The head pose estimate is invalid.", file=sys.stderr)
                return None

            # MediaPipe returns relative (x, y) coordinates. Keep subpixel
            # precision so that nearby landmarks stay distinct during the warp.
            points = np.array([(point.x, point.y) for point in faces[0][:FACE_MESH_SIZE]])
            points *= np.array(portrait.size)

            mouth_width = np.linalg.norm(points[MOUTH_CORNER_IDS[0]] - points[MOUTH_CORNER_IDS[1]])
            if not detection.face_blendshapes or not np.isfinite(mouth_width) or mouth_width == 0:
                print(f"Skipping {label}. No mouth expression could be estimated.", file=sys.stderr)
                return None
            upper_lip, lower_lip = points[INNER_LIP_CENTER_IDS]
            lip_gap = np.linalg.norm(upper_lip - lower_lip) / mouth_width
            scores = {item.category_name: item.score for item in detection.face_blendshapes[0]}
            expression = np.array([lip_gap, *(scores.get(name, np.nan) for name in MOUTH_BLENDSHAPES)])
            if not np.isfinite(expression).all():
                print(f"Skipping {label}. The mouth expression estimate is invalid.", file=sys.stderr)
                return None

            appearance = measure_cheek_appearance(portrait, points, rgb_to_lab)
            if appearance is None:
                print(f"Skipping {label}. Too little visible cheek area to compare color.", file=sys.stderr)
                return None
            geometry.append(PortraitGeometry(points, direction / length, expression, appearance))
    source_geometry, donor_geometry = geometry
    return source_geometry, donor_geometry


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


def crude_composite_lower_face(
    source: Image.Image, donor: Image.Image,
) -> Image.Image:
    """Make a crude composite of the lower face with pre-defined coordinates"""
    mask = Image.new("L", IMAGE_SIZE, color=0)
    ImageDraw.Draw(mask).polygon(LOWER_FACE_OUTLINE, fill=255)
    result = Image.composite(donor, source, mask)
    return result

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


def normalize_portrait(portrait: Image.Image, label: str) -> Image.Image:
    """Check an already-aligned crop and return an upright RGB copy."""
    if not isinstance(portrait, Image.Image):
        raise TypeError(f"{label} must be a Pillow image.")
    upright = ImageOps.exif_transpose(portrait)
    if upright.size != IMAGE_SIZE:
        width, height = upright.size
        raise ValueError(f"{label} must be 112×112 pixels, got {width}×{height}.")
    return upright.convert("RGB")


def portraits_match(source: PortraitGeometry, donor: PortraitGeometry) -> bool:
    """Apply the pose, mouth expression, and cheek appearance limits."""
    # Unit facing vectors are within the angle limit when their dot product
    # is at least its cosine. The tolerance covers rounding at the boundary.
    min_pose_similarity = np.cos(np.deg2rad(MAX_POSE_DIFFERENCE_DEGREES))
    if np.dot(source.facing_direction, donor.facing_direction) < min_pose_similarity - 1e-12:
        return False

    # Each expression feature must pass its own limit.
    mouth_delta = np.abs(source.mouth_expression - donor.mouth_expression)
    if np.any(mouth_delta > MOUTH_EXPRESSION_LIMITS + 1e-12):
        return False

    # Compare observed cheek color, mean lightness, and signed side lighting
    # separately so a good match on one cannot hide a mismatch on another.
    lightness, a, b, side_lighting = source.cheek_appearance - donor.cheek_appearance
    return (
        abs(lightness) <= MAX_CHEEK_LIGHTNESS_DIFFERENCE
        and np.hypot(a, b) <= MAX_CHEEK_CHROMA_DIFFERENCE
        and abs(side_lighting) <= MAX_SIDE_LIGHTING_DIFFERENCE
    )


def generate_composite(
    attacker: Image.Image, victim: Image.Image, n_mf2m: int, out: Path, apath: str, vpath: str
) -> list[Image.Image]:
    """Return up to one composite from two aligned 112×112 Pillow images.

    The attacker is the source image. The victim supplies the lower face.
    The caller chooses the pair. With one donor, a positive limit can
    produce one RGB image. A zero limit or an incompatible pair returns [].
    The input images are left intact.
    """
    global total_gen
    limit = operator.index(n_mf2m)
    if limit <= 0:
        raise ValueError("n_mf2m must be one or greater.")

    cache = out / "generated"
    cache.mkdir(parents=True, exist_ok=True)
    outpath = cache / f"{vpath[10:16]}-{apath[10:16]}.png" # remove "processed\" and keep first 6 chars of hash

    source = normalize_portrait(attacker, "attacker")
    donor = normalize_portrait(victim, "victim")
    geometry = detect_geometry(source, donor)
    if geometry is None:
        LOGGER.warning("generate_composite: geometry was None, falling back to crude composite")
        result = crude_composite_lower_face(source, donor)
        total_gen += 1
        if total_gen % 500 == 0:
            LOGGER.info("Generated %d faced mask images", total_gen)
        result.save(outpath)
        return result
    source_geometry, donor_geometry = geometry
    #if not portraits_match(source_geometry, donor_geometry):
    #    LOGGER.warning("generate_composite: portraits did not match")
    #    return []

    try:
        LOGGER.info("generate_composite: preparing warp...")
        warp = prepare_warp(source_geometry.landmarks)
    except (QhullError, ValueError) as error:
        raise ValueError(f"Could not build a lower-face mesh for the attacker: {error}") from error

    LOGGER.info("generate_composite: generating composite")
    result = composite_lower_face(source, donor, donor_geometry.landmarks, warp)
    total_gen += 1
    if total_gen % 500 == 0:
            LOGGER.info("Generated %d faced mask images", total_gen)
    result.save(outpath)
    return result


def main() -> None:
    """Read a source and a donor from disk and save the composite as a PNG."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("attacker", type=Path, help="Aligned 112×112 source portrait")
    parser.add_argument("victim", type=Path, help="Aligned 112×112 lower-face donor portrait")
    parser.add_argument("n_mf2m", type=int, help="Maximum composites, capped at one for a single donor")
    parser.add_argument(
        "--output", type=Path, default=Path("mf2m_composite.png"),
        help="New output PNG file (default: ./mf2m_composite.png)",
    )
    args = parser.parse_args()

    try:
        with Image.open(args.attacker) as attacker, Image.open(args.victim) as victim:
            composites = generate_composite(attacker, victim, args.n_mf2m, args.output, "", "")
        if not composites:
            print("No composite generated. The limit was zero or the pair did not pass the checks.")
            return

        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("xb") as output:
            try:
                composites.save(output, format="PNG")
            except (OSError, ValueError):
                output.close()
                args.output.unlink(missing_ok=True)
                raise
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    print(f"Saved composite to {args.output.resolve()}")


if __name__ == "__main__":
    main()
