#!/usr/bin/env python3
"""
Inference only demo: score one simulated printed lower face attack pair.
reads a finished evaluation run and its attack run, picks one attack pair, 
rebuilds the composite, embeds three images with the frozen model, and
prints the cosine similarity of the plain masked attacker and of the 
composite against the victim's unmasked reference, next to the threshold 
frozen on calibration data.
Example: python demo_pair.py --run runs/maskinv --attack runs/maskinv_attack \ 
            --repo external/Masked-Face-Recognition-KD \
            -- checkpoint weights/MaskInvHG_backbone.pth --pick success
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
from PIL import Image, ImageDraw

import face_pipeline as fp
from attack_test import embed
from mf2m_composite import generate_composite

def pick_row(pairs: pd.DataFrame, which: str, index: int | None) -> pd.Series:
    """ --row wins, otherwise, the highest (success) or lowest (reject) composite score is picked. """
    if index is not None:
        return pairs.iloc[index]
    ordered = pairs.sort_values("composite_score", ascending=(which == "reject"))   
    return ordered.iloc[0]

def save_montage(images: list, captions: list, path: Path, scale: int = 2) -> None:
    size = 112 * scale
    sheet = Image.new("RGB", (size * len(images), size + 40), "white")
    draw = ImageDraw.Draw(sheet)
    for column, (image, caption) in enumerate(zip(images, captions)):
        sheet.paste(image.resize((size, size), Image.LANCZOS), (column * size, 0))
        draw.text((column * size + 6, size + 12), caption, fill="black")
    sheet.save(path)

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", type=Path, required=True, help="Evaluation run (baseline_results.json)")
    p.add_argument("--attack", type=Path, required=True, help="Attack run (attack_pairs_scores.csv)")
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--pick", choices=["success", "reject"], default="success", help="Show the attack pair with the highest or lowest composite score.")
    p.add_argument("--row", type=int, default=None, help="Row of attack_pairs_scores.csv (overrides --pick).")
    p.add_argument("--output", type=Path, default=Path("demo_result.png"))
    args = p.parse_args()

    run = args.run.resolve()
    config = json.loads((run / "run_config.json").read_text())
    results = json.loads((run / "baseline_results.json").read_text())
    provenance = results["provenance"]
    if fp.sha256_file(args.checkpoint) != provenance["checkpoint_sha256"]:
        raise SystemExit("--checkpoint differs from the checkpoint used in --run")
    threshold = float(results["scenarios"]["NM"]["calibration_operating_point"]["threshold"])
    cache_root = Path(config["cache_root"])

    pairs = pd.read_csv(args.attack / "attack_pairs_scores.csv")
    row = pick_row(pairs, args.pick, args.row)

    def load(rel: str) -> Image.Image:
        with Image.open(cache_root / rel) as handle:
            return handle.convert("RGB")

    victim, attacker = load(row.victim_path), load(row.attacker_path)
    produced = generate_composite(attacker, victim, 1)
    if isinstance(produced, (list, tuple)):
        produced = produced[0] if produced else None
    if produced is None:
        raise SystemExit("No composite could be generated for this pair -> try another row.")

    model_args = SimpleNamespace(repo=args.repo, checkpoint=args.checkpoint, device=args.device, seed=results["seed"],
                                 torch_threads=1, alignment=config["alignment"], normalization=provenance["normalization"],
                                 channel_order=provenance["channel_order"], flip_test=provenance["flip_test"], model_name=provenance["method"].split(" frozen")[0])
    model, _ = fp.load_maskinv(model_args)
    options = dict(device=args.device, normalization=provenance["normalization"], channel_order=provenance["channel_order"], flip_test=provenance["flip_test"], batch_size=3)
    reference,plain, printed = embed(model, [victim, attacker, produced], **options)
    plain_score, printed_score = float(reference @ plain), float(reference @ printed)

    verdict = lambda s: "ACCEPT" if s >= threshold else "REJECT"
    print(f"Model:  {provenance['method']}")
    print(f"Victim: {row.victim_identity}    Attacker: {row.attacker_identity}")
    print(f"Threshold (frozen on calibration): {threshold:.4f}")
    print(f"Plain masked attacker score: {plain_score:.4f} -> {verdict(plain_score)}")
    print(f"Printed lower face mask score: {printed_score:.4f} -> {verdict(printed_score)}")
    print(f"(saved scores for this pair: plain {row.raw_score:+.4f}, composite {row.composite_score:+.4f})")

    save_montage([victim, attacker, produced], ["Victim reference", "Masked Attacker", "Composite"], args.output)
    print(f"Saved {args.output}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())