#!/usr/bin/env python3
"""
A simulated printed lower face attack on a frozen face verification model. 
For each user, the attacker's masked, aligned 112x112 photo has its mask region replaced by the user's unmasked lower face.
"""
from __future__ import annotations
import argparse
import json
import logging
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from PIL import Image

import face_pipeline as fp
from baseline_embeddings import *
from mf2m_composite import generate_composite

LOGGER = logging.getLogger("attack")

def composite(attacker: Image.Image, victim: Image.Image, top_row: int, blend: int) -> Image.Image:
    """
    Paste  the victim's lower face (rows >= top_row) over attacker's masked region.
    """
    a = np.array(attacker.convert("RGB"), dtype=np.float32)
    v = np.array(victim.convert("RGB"), dtype=np.float32)
    if a.shape != (112, 112, 3) or v.shape != a.shape:
        raise ValueError(f"Expected 112x112x3 images, got {a.shape} and {v.shape}")
    weight = np.clip((np.arange(112, dtype=np.float32) - top_row) / max(blend, 1), 0.0, 1.0)[:, None, None]
    return Image.fromarray(np.clip(a * (1.0 - weight) + v * weight, 0, 255).astype(np.uint8))

def build_attack_pairs(frame: pd.DataFrame, per_victim: int, seed: int) -> pd.DataFrame:
    """
    Victim reference (verification unmasked) vs attacker masked , test split only
    """
    rng = np.random.default_rng(seed)
    test = frame[(frame.split == "test") & (frame.status == "ok") & (frame.origin == "verification")]
    victims = test[test.condition == "unmasked"].sort_values("sample_id").drop_duplicates("identity")
    masked = test[test.condition == "masked"].sort_values("sample_id")
    rows = []
    for victim in victims.itertuples():
        pool = masked[masked.identity != victim.identity]
        if pool.empty:
            continue
        chosen = rng.choice(len(pool), size=min(per_victim, len(pool)), replace=False)
        for index in sorted(chosen):
            attacker = pool.iloc[int(index)]
            rows.append({"victim_identity": victim.identity, 
                         "victim_sample": victim.sample_id,
                         "victim_path": victim.processed_path,
                         "attacker_identity": attacker.identity,
                         "attacker_sample": attacker.sample_id,
                         "attacker_path": attacker.processed_path
                         })
    return pd.DataFrame(rows)

def embed(model, images: list, device: str, normalization: str, channel_order: str, flip_test: bool, batch_size: int) -> np.ndarray:
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(images), batch_size):
            array = np.stack([np.asarray(image.convert("RGB")) for image in images[start:start + batch_size]])
            tensor = torch.from_numpy(fp.torch_input(array, normalization, channel_order)).to(device)
            output = model(tensor)
            if flip_test:
                output = output + model(torch.flip(tensor, dims=[3]))
            vectors.append(output.float().cpu().numpy())
    return fp.normalize_embeddings(np.concatenate(vectors))

def rate(numerator: int, denominator: int) -> dict:
    return {
        "value": numerator / denominator if denominator else None,
        "numerator": int(numerator),
        "denominator": int(denominator)
    }

def summarize(pairs: pd.DataFrame, threshold: float) -> dict:
    """
    Compute attack success rate and false acceptance rate, with per pair count for every rate, at a given threshold.
    """
    raw = pairs.raw_score.to_numpy()
    comp = pairs.composite_score.to_numpy()
    return {
        "threshold": threshold,
        "pairs": len(pairs),
        "victims": int(pairs.victim_identity.nunique()),
        "attackers": int(pairs.attacker_identity.nunique()),
        "attack_success_rate_printed_mask": rate(int((comp >= threshold).sum()), len(comp)),
        "acceptance_rate_plain_masked_impostor_same_pairs": rate(int((raw >= threshold).sum()), len(raw)),
        "mean_score_printed_mask": float(comp.mean()),
        "mean_score_plain_masked": float(raw.mean()),
        "victims_breached_at_least_once": rate(int(pairs[pairs.composite_score >= threshold].victim_identity.nunique()), int(pairs.victim_identity.nunique()))
    }

def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="Evaluation run finished (has baseline_results.json)")
    p.add_argument("--output", type=Path, required=True, help="New output directory")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--attackers-per-victim", type=int, default=5)
    p.add_argument("--mask-top-row", type=int, default=66, help="First row replaced by the victim's lower face")
    p.add_argument("--blend", type=int, default=4, help="Number of rows over which to blend the victim's lower face into the attacker's masked region")
    p.add_argument("--examples", type=int, default=8, help="Example composite images to save for each victim")
    return p

def main(argv=None) -> int:
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    run = args.run.resolve()
    config = json.loads((run / "run_config.json").read_text())
    results = json.loads((run / "baseline_results.json").read_text())
    if config["alignment"] == "pad":
        raise ValueError("The attack composites need aligned faces, not padded ones. Use --alignment mtcnn or prealigned.")
    nm = results["scenarios"].get("NM", {})
    if nm.get("status") != "evaluated":
        raise ValueError("The run has no evaluated NM scenario to take the frozen threshold from.")
    provenance = results["provenance"]
    if fp.sha256_file(args.checkpoint) != provenance["checkpoint_sha256"]:
        raise ValueError("--checkpoint differs from the checkpoint used in the run.")
    threshold = float(nm["calibration_operating_point"]["threshold"])
    cache_root = Path(config["cache_root"])
    manifest = run / ("manifest_eval.csv" if (run / "manifest_eval.csv").exists() else "manifest.csv")
    frame = pd.read_csv(manifest, keep_default_na=False)

    pairs = build_attack_pairs(frame, args.attackers_per_victim, results["seed"])
    if pairs.empty:
        raise ValueError("No attack pairs could be built from the run's manifest, need test identities with masked and unmasked photos.")
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)

    def load(rel: str) -> Image.Image:
        with Image.open(cache_root / rel) as handle:
            return handle.convert("RGB")

    victims = [load(p) for p in pairs.victim_path]
    attackers = [load(p) for p in pairs.attacker_path]
    #composites = [composite(a, v, args.mask_top_row, args.blend) for a, v in zip(attackers, victims)]
    composites, kept = [], []
    for i, (a, v) in enumerate(zip(attackers, victims)):
        try:
            produced = generate_composite(a, v, 1)
        except ValueError as error:
            LOGGER.warning("Skipping pair %d: %s", i, error)
            continue
        if isinstance(produced, (list, tuple)):  # [] means no composite was made
            produced = produced[0] if produced else None
        if produced is not None:
            composites.append(produced)
            kept.append(i)
    skipped = len(pairs) - len(kept)
    LOGGER.info("Composites made for %d of %d pairs (%d skipped)", len(kept), len(pairs), skipped)
    if not kept:
        raise ValueError("No composites could be generated; check landmark detection on the attacker photos.")
    pairs = pairs.iloc[kept].reset_index(drop=True)
    victims = [victims[i] for i in kept]
    attackers = [attackers[i] for i in kept]

    model_args = SimpleNamespace(
        repo=args.repo, 
        checkpoint=args.checkpoint, 
        device=args.device, 
        seed=results["seed"], 
        torch_threads=args.torch_threads, 
        alignment=config["alignment"], 
        normalization=provenance["normalization"], 
        channel_order=provenance["channel_order"], 
        flip_test=provenance["flip_test"], 
        model_name=provenance["method"].split(" frozen")[0])

    model, _ = fp.load_maskinv(model_args)
    options = dict(device=args.device, normalization=provenance["normalization"], channel_order=provenance["channel_order"], flip_test=provenance["flip_test"], batch_size=args.batch_size)
    LOGGER.info("Embedding references...")
    reference = embed(model, victims, **options)
    LOGGER.info("Embedding attackers...")
    raw = embed(model, attackers, **options)
    LOGGER.info("Embedding composites...")
    printed = embed(model, composites, **options)
    pairs["raw_score"] = np.einsum("ij,ij->i", reference, raw).astype(np.float64)
    pairs["composite_score"] = np.einsum("ij,ij->i", reference, printed).astype(np.float64)
    pairs.to_csv(out / "attack_pairs_scores.csv", index=False)

    summary = summarize(pairs, threshold)
    summary.update({
        "model": provenance["method"],
        "source_run": str(run),
        "ordinary_NM_impostor_FAR_at_same_threshold_test": nm["test_at_frozen_threshold"]["FAR"],
        "composite_method": "mf2m_composite.generate_composite (landmark-warped lower face; pose/expression/cheek matching check disabled)",
        "pairs_requested": int(skipped + len(pairs)),
        "composites_skipped": int(skipped),
        "limitations": ["Limitations include it being a digital composite rather than a physical print/replay attack; there is no liveness or PAD evaluated.",
                        "The image pairs share victims and attackers, so counts are not independent trials.",
                        "The threshold is frozen from NM calibration, so nothing is tuned on the attack data."]
    })
    fp.write_json(out / "attack_results.json", summary)

    # simplified example composites: victim reference, attacker masked, composite, and victim unmasked for comparison
    count = min(args.examples, len(pairs))
    if count:
        sheet = Image.new("RGB", (112 * 3, 112 * count))
        for row in range(count):
            for column, image in enumerate((victims[row], attackers[row], composites[row])):
                sheet.paste(image, (column * 112, row * 112))
        sheet.save(out / "attack_examples.png")
    LOGGER.info("Attack success %s vs ordinary NM FAR %s", summary["attack_success_rate_printed_mask"], summary["ordinary_NM_impostor_FAR_at_same_threshold_test"])
    return 0

if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(2)