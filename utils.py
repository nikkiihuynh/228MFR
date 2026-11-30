"""
Helpful utilities for generating plots, seeding, building a report, etc.
"""

from pathlib import Path
from typing import Any
from PIL import Image, ImageOps

import matplotlib
matplotlib.use("Agg")  # Works on headless servers and Windows without a GUI.
import matplotlib.pyplot as plt

import random
import numpy as np
import platform
import json
import subprocess
import hashlib

from logger import *

# region: global constants
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".jfif", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
FEATURES = ["width", "height", "aspect_ratio", "brightness", "contrast", "entropy", "sharpness", "dark_fraction", "bright_fraction"]
CONDITIONS = {"NM": ("unmasked", "masked"), "MM": ("masked", "masked"), "NN": ("unmasked", "unmasked")}
CAPTIONS: dict[str, str] = {}
# endregion

def write_json(path: Path, value: Any) -> None:
    """Write strict JSON: NaN/Infinity are forbidden to prevent ambiguous metrics."""

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            value, 
            indent=2, 
            ensure_ascii=False, 
            allow_nan=False, 
            default=str
        ), 
        encoding="utf-8"
    )


def seed_everything(seed: int) -> None:
    """Seed Python/NumPy; torch is configured separately only if requested."""

    random.seed(seed)
    np.random.seed(seed)


def configure_torch(seed: int, threads: int) -> None:
    """Apply deterministic torch settings before either alignment or inference."""

    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("This mode needs PyTorch; see requirements-model.txt and README") from exc

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_num_threads(threads)


def sha256_file(path: Path) -> str:
    """Hash large model files in chunks rather than loading them a second time."""

    digest = hashlib.sha256()

    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    
    return digest.hexdigest()


def pixel_hash(image: Image.Image) -> str:
    """Detect exact decoded duplicates even when filenames/encodings differ."""

    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def package_versions() -> dict:
    """Record actual installed versions, not just dependency constraints."""

    import importlib.metadata
    result = {
        "python": platform.python_version(), 
        "platform": platform.platform()
    }

    for name in ["numpy", "pandas", "Pillow", "scipy", "scikit-learn", "matplotlib", "torch", "facenet-pytorch"]:

        try:

            result[name] = importlib.metadata.version(name)

        except importlib.metadata.PackageNotFoundError:

            result[name] = "not installed"

    return result


def git_state(repo: Path) -> dict:
    """Record commit and dirty state; return unknown outside a Git repository."""

    def run(*args):
        return subprocess.check_output(
            ["git", "-C", str(repo), *args], 
            stderr=subprocess.DEVNULL, 
            text=True
        ).strip()

    try:

        return {
            "commit": run("rev-parse", "HEAD"), 
            "dirty": bool(run("status", "--porcelain"))
        }

    except (OSError, subprocess.CalledProcessError):

        return {
            "commit": None, 
            "dirty": None
            }


def save_figure(fig, out: Path, name: str, caption: str) -> None:
    """Outfit every figure with a title/axes, an embedded caption, and a caption index. Save the figure."""

    out.mkdir(parents=True, exist_ok=True)

    import textwrap

    wrapped = textwrap.fill(caption, width=110)

    fig.text(0.02, 0.015, wrapped, va="bottom", fontsize=8)
    fig.tight_layout(rect=(0, 0.06 + 0.022 * (len(wrapped.splitlines()) - 1), 1, 1))
    fig.savefig(out / f"{name}.png", dpi=160)
    fig.savefig(out / f"{name}.pdf")
    plt.close(fig)

    CAPTIONS[name] = caption
    write_json(out / "captions.json", CAPTIONS)

