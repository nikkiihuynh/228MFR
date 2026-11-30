"""Perform audit of images: Image integrity, quality measurements, and caching"""

# region: imports
import os
import warnings
import numpy as np
import pandas as pd

from collections import defaultdict
from pathlib import Path
from PIL import Image, ImageOps
from scipy.ndimage import laplace
from utils import *
from preprocess import *
from logger import *
# endregion

def audit_images(frame: pd.DataFrame, root: Path, out: Path, args) -> pd.DataFrame:
    """Decode every image, quarantine bad inputs, and save lossless processed PNGs.

    Originals are never edited. Missingness is an audit statistic; no fabricated
    identity/condition/image values are imputed. Very dark or blurred images are
    flagged for review, retained by default to avoid selective evaluation bias.
    """
    aligner = make_aligner(args.alignment, args.device)
    cache = out / "processed"
    cache.mkdir()
    records = []

    for index, row in enumerate(frame.to_dict("records")):
        
        record = {**row, "status": "ok", "reason": "", "processed_path": ""}
        
        try:
            
            path = root / row["relative_path"]
            record["file_sha256"] = sha256_file(path)
            
            with warnings.catch_warnings():
                
                warnings.simplefilter("error", Image.DecompressionBombWarning)
                
                with Image.open(path) as handle:
                
                    if getattr(handle, "n_frames", 1) != 1:
                        raise ValueError("animated_or_multiframe_image")
                
                    handle.load()  # Strict decoder; do not enable LOAD_TRUNCATED_IMAGES.
                    record["source_mode"] = handle.mode
                    image = ImageOps.exif_transpose(handle).convert("RGB")
            
            record.update(image_statistics(image))
            record["pixel_sha256"] = pixel_hash(image)
            
            if min(image.size) < args.min_side:
                raise ValueError("image_below_minimum_side")
            
            transformed, meta = preprocess_image(image, args.alignment, aligner, args.multiple_faces)
            
            record.update(meta)
            record["processed_sha256"] = pixel_hash(transformed)
            
            target = cache / f"{row['sample_id']}.png"
            transformed.save(target)
            
            record["processed_path"] = target.relative_to(out).as_posix()
        
        except (OSError, ValueError, RuntimeError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            record.update(status="rejected", reason=f"{type(exc).__name__}: {exc}")
        
        records.append(record)
        
        if (index + 1) % 500 == 0:
            LOGGER.info("Audited %d/%d images", index + 1, len(frame))
    
    return pd.DataFrame(records)


def quarantine_duplicates(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Find raw/decoded/processed exact duplicates; quarantine conflicting labels.

    Build duplicate components across all three hashes. A component may contain
    different raw files that become identical after preprocessing. If identity OR
    mask labels conflict, all component members are quarantined for manual review.
    Otherwise prefer verification over training and retain one stable representative.
    Near duplicates require human review; this is not a perceptual deduplicator.
    """
    
    frame = frame.copy()
    active = list(frame.index[frame.status == "ok"])
    parent = {i: i for i in active}
    
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[b] = a
    
    for column in ["file_sha256", "pixel_sha256", "processed_sha256"]:
        
        if column not in frame:
            continue
        
        first = {}
        
        for i in active:
            value = frame.at[i, column]
        
            if pd.isna(value):
                continue
        
            if value in first:
                union(first[value], i)
            else:
                first[value] = i
    
    groups = defaultdict(list)
    
    for i in active:
        groups[find(i)].append(i)
    
    details = []
    
    for members in groups.values():
    
        if len(members) < 2:
            continue
    
        group = frame.loc[members]
        conflict = group.identity.nunique() > 1 or group.condition.nunique() > 1
        winner = None if conflict else sorted(members, key=lambda i: (frame.at[i, "origin"] != "verification", frame.at[i, "relative_path"]))[0]
        component_id = min(group.sample_id)
    
        for i in members:
    
            details.append({"duplicate_group": component_id, 
                            "sample_id": frame.at[i, 
                            "sample_id"],
                            "relative_path": frame.at[i, 
                            "relative_path"], 
                            "label_conflict": conflict,
                            "retained": i == winner})
    
            if i != winner:
                frame.loc[i, ["status", "reason"]] = ["quarantined", "duplicate_label_conflict" if conflict else "exact_duplicate"]
    
    return frame, pd.DataFrame(details, columns=["duplicate_group", "sample_id", "relative_path", "label_conflict", "retained"])


def image_statistics(image: Image.Image) -> dict:
    """Measure original oriented RGB image; sharpness is a proxy, not face quality.

    Gray intensity is in [0,1]. Laplacian variance is computed after resizing the
    gray image to 112x112, reducing resolution confounding across conditions.
    """
    gray_image = image.convert("L")
    gray = np.asarray(gray_image, dtype=np.float32) / 255.0

    histogram = np.bincount(np.asarray(gray_image).ravel(), minlength=256).astype(float)
    probability = histogram[histogram > 0] / histogram.sum()
    
    small = np.asarray(gray_image.resize((112, 112), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    w, h = image.size
    
    return {"width": w, 
            "height": h, 
            "aspect_ratio": w / h,
            "brightness": float(gray.mean()), 
            "contrast": float(gray.std()),
            "entropy": float(-(probability * np.log2(probability)).sum()),
            "sharpness": float(laplace(small).var()),
            "dark_fraction": float((gray < 0.05).mean()),
            "bright_fraction": float((gray > 0.95).mean())}