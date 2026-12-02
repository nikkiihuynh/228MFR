#!/usr/bin/env python3
"""CS228 Checkpoint 1: auditable masked-face preprocessing and verification.

Sections follow the checkpoint: data engineering (II), EDA (III), baseline (IV).
The CLI also provides a structure-only inventory and an optional pixel/PCA sanity
baseline. The requested MaskInv baseline always requires real pretrained weights;
there is no random-model fallback. See README.md for assumptions and commands.
"""

# region: imports
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys

import pandas as pd

from logger import *
from utils import *
from audit import *
from identity_parser import *
from data_split import *
from eda import *
from baseline_eval import *
from gen_report import *
# endregion


def parser() -> argparse.ArgumentParser:
    """Define all options in one documented CLI; a fresh output directory is required."""

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)

    p.add_argument("--model-name", 
                   default="MaskInv", 
                   help="Label recorded in results")

    p.add_argument("--reuse-train-overlap", 
                   choices=["none", "unmasked", "all"], 
                   default="none", 
                   help="Evaluation-only: reuse train photos of verification identities (unmasked enables NN)")
    
    p.add_argument("--data-root", 
                   type=Path, 
                   help="Dataset containing train/ and verification/")

    p.add_argument("--output", 
                   type=Path, 
                   required=True, 
                   help="New output directory; existing directories are never overwritten")
    
    p.add_argument("--structure", 
                   type=Path, 
                   help="Optional TREE /F listing; alone produces listing-only inventory")

    p.add_argument("--evaluate-run", 
                   type=Path, 
                   help="Reuse an existing prepared run in a new output directory")
    
    p.add_argument("--metadata", 
                   type=Path, 
                   help="Verified dataset provenance JSON")

    p.add_argument("--aliases", 
                   type=Path, 
                   help="Audited origin,folder,identity CSV")

    p.add_argument("--alignment", 
                   choices=["pad", "mtcnn", "prealigned"], 
                   default="pad")

    p.add_argument("--multiple-faces", 
                   choices=["reject", "largest"], 
                   default="reject")

    p.add_argument("--min-side", 
                   type=int, 
                   default=16)

    p.add_argument("--seed", 
                   type=int, 
                   default=42)

    p.add_argument("--calibration-fraction", 
                   type=float, 
                   default=0.3)

    p.add_argument("--baseline", 
                   choices=["none", "maskinv", "pixel-pca"], 
                   default="none")

    p.add_argument("--repo", 
                   type=Path, 
                   help="Local clone of official Masked-Face-Recognition-KD repository")
    
    p.add_argument("--checkpoint", 
                   type=Path, 
                   help="Official pretrained MaskInv backbone state dictionary")
    
    p.add_argument("--device", 
                   default="cpu", 
                   help="Torch device: cpu, cuda, cuda:0, ...")
    
    p.add_argument("--batch-size", 
                   type=int, 
                   default=32)
    
    p.add_argument("--torch-threads", 
                   type=int, 
                   default=1)
    
    p.add_argument("--normalization", 
                   choices=["half", "arcface128"], 
                   default="half")
    
    p.add_argument("--channel-order", 
                   choices=["RGB", "BGR"], 
                   default="RGB")
    
    p.add_argument("--flip-test", 
                   action="store_true", 
                   help="Sum original and flipped embeddings before unit normalization")
    
    p.add_argument("--target-far", 
                   type=float, 
                   default=0.01)
    
    p.add_argument("--reuse-max-per-identity", 
                   type=int, 
                   default=0, 
                   help="Cap reused train images per identity and condition (0 = no cap)")
    
    p.add_argument("--scenarios", 
                   nargs="+", 
                   choices=list(CONDITIONS), 
                   default=["NM", "MM", "NN"])
    
    p.add_argument("--pairs-per-identity", 
                   type=int, 
                   default=20)
    
    p.add_argument("--max-pairs-per-class", 
                   type=int, 
                   default=10000)
    
    p.add_argument("--pca-components", 
                   type=int, 
                   default=64)
    
    p.add_argument("--pca-fit-cap", 
                   type=int, 
                   default=5000)

    return p


def main(argv=None) -> int:
    """Run listing inventory, preprocessing/EDA, or evaluation of a prepared run."""

    import shutil
    
    # parse arguments, check argument validity

    args = parser().parse_args(argv)
    CAPTIONS.clear()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    
    if not 0 < args.calibration_fraction < 1 or not 0 <= args.target_far < 1:
        raise ValueError("Calibration fraction must be in (0,1) and target FAR in [0,1)")
    
    for value in [args.min_side, 
                  args.batch_size, 
                  args.pairs_per_identity, 
                  args.max_pairs_per_class,
                  args.pca_components, 
                  args.pca_fit_cap, 
                  args.torch_threads]:
    
        if value < 1:
            raise ValueError("Sizes, counts and thread limits must be positive")
    
    if args.pca_fit_cap < 3:
        raise ValueError("--pca-fit-cap must be at least 3")
    
    if len(set(args.scenarios)) != len(args.scenarios):
        raise ValueError("Each scenario may be specified only once")
    
    if args.evaluate_run and (args.data_root or args.structure or args.aliases):
        raise ValueError("--evaluate-run reuses the source manifest; do not also supply input data/aliases/structure")
    
    if args.evaluate_run and args.baseline == "none":
        raise ValueError("--evaluate-run requires a baseline")
    
    if not args.data_root and not args.structure and not args.evaluate_run:
        raise ValueError("Supply --data-root, --structure or --evaluate-run")
    
    
    # Required before the first CUDA call, including optional face detection.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    seed_everything(args.seed)
    
    out = args.output.resolve()
    out.mkdir(parents = True, exist_ok = False)
    aliases = read_aliases(args.aliases)
    
    if args.structure:
    
        result = structure_inventory(args.structure, out, aliases)
        LOGGER.info("Listing inventory: %s", out / "structure_inventory.json")
    
        if not args.data_root:
            return 0
    
    write_json(out / "environment.json", package_versions())
    
    shutil.copy2(Path(__file__), out / "source_snapshot.py")
    
    metadata = json.loads(args.metadata.read_text(encoding="utf-8")) if args.metadata else {
        "name": "unknown", 
        "origin_url": "unknown", 
        "citation": "unknown", 
        "license": "unknown",
        "access_terms": "unknown", 
        "sessions": "unknown", 
        "identity_mapping_verified": False
    }
    
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config["source_git"] = git_state(Path(__file__).parent)
    config["source_sha256"] = sha256_file(Path(__file__))
    config["dataset_metadata"] = metadata
    
    if args.evaluate_run:
        
        source = args.evaluate_run.resolve()
        old_config = json.loads((source / "run_config.json").read_text())
        
        if args.seed != old_config["seed"]:
            raise ValueError("Reuse the prepared run seed via --seed to preserve its documented protocol")
        
        args.cache_root = Path(old_config.get("cache_root", str(source)))
        args.alignment = old_config["alignment"]
        config.update(dataset_root=old_config["dataset_root"], alignment=args.alignment, cache_root=str(args.cache_root))
        
        if not args.metadata:
            metadata = old_config["dataset_metadata"]
            config["dataset_metadata"] = metadata
        
        frame = pd.read_csv(source / "manifest.csv", keep_default_na=False)
        
        for column in FEATURES:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
        
        assert_disjoint(frame)
        
        summary = json.loads((source / "data_summary.json").read_text())
        
        shutil.copy2(source / "run_config.json", out / "preparation_config.json")
        shutil.copy2(source / "environment.json", out / "preparation_environment.json")
        shutil.copy2(source / "manifest.csv", out / "manifest.csv")
        shutil.copy2(source / "data_summary.json", out / "data_summary.json")
        
        if (source / "figures").exists():
            
            # Only copy preparation figures, not an earlier baseline's evaluation.
            (out / "figures").mkdir()
            
            for path in (source / "figures").glob("0*"):
                if not path.name.startswith("08_"):
                    shutil.copy2(path, out / "figures" / path.name)
            
            caption_path = source / "figures" / "captions.json"
            
            if caption_path.exists():
                CAPTIONS.update({k: v for k, v in json.loads(caption_path.read_text()).items() if k.startswith("0") and not k.startswith("08_")})
    
    else:
        
        root = args.data_root.resolve()
        
        args.cache_root = out
        
        config.update(dataset_root=str(root), cache_root=str(out))
        
        write_json(out / "run_config.json", config)
        
        if args.alignment == "mtcnn":
            configure_torch(args.seed, args.torch_threads)
        
        frame, issues = scan_dataset(root, aliases)
        issues.to_csv(out / "schema_issues.csv", index=False)
        
        pair_file = root / "verification" / "masked_pairs.txt"
        config["supplied_pairs_file"] = {"present": pair_file.exists(), "sha256": sha256_file(pair_file) if pair_file.exists() else None,
                                         "used": False, "reason": "Unknown format; custom disjoint protocol generated instead. See README."}
        
        # perform the image audit
        frame = audit_images(frame, root, out, args)
        frame, duplicates = quarantine_duplicates(frame)
        duplicates.to_csv(out / "duplicate_audit.csv", index=False)
        
        # Save audit even if too few usable identities prevent a valid split.
        frame.to_csv(out / "image_audit.csv", index=False)
        frame = assign_splits(frame, args.seed, args.calibration_fraction)
        frame.to_csv(out / "manifest.csv", index=False)
        
        summary = quality_tables(frame, out)
        run_eda(frame, out, args.seed)
    
    write_json(out / "run_config.json", config)
    
    if args.baseline == "maskinv" and args.alignment == "pad":
        LOGGER.warning("Padding does not align faces. Treat pad-mode model results as a preprocessing ablation, not an aligned MaskInv reference.")

    # Both embedding extractors resolve cached images through the prepared run.
    # added 11/28/26
    if args.reuse_train_overlap != "none":
        frame = reuse_train_overlap_for_eval(frame, args.reuse_train_overlap, args.reuse_max_per_identity)
        frame.to_csv(out / "manifest_eval.csv", index=False)
        frame[frame.source == "train_reused"][["identity", "folder", "relative_path", "condition", "split"]].to_csv(
            out / "reused_train_audit.csv", index=False)
        LOGGER.warning("Reusing %d train images for evaluation only; audit reused_train_audit.csv", 
                        int((frame.source == "train_reused").sum()))
    # addition ends here
    
    result = evaluate_baseline(frame, out, args)
    build_report(out, summary, result, metadata)
    
    LOGGER.info("Complete: %s", out / "report.html")
    
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(2)
