"""Reviewable report scaffold and end-user CLI"""

# region: imports
from utils import *
# endregion

def build_report(out: Path, summary: dict, result: dict, metadata: dict) -> None:
    """Generate a standalone HTML report scaffold with measured outputs and figures.
    """
    
    import html
    
    escape = lambda value: html.escape(str(value))
    
    blocks = ["<!doctype html><html lang='en'><meta charset='utf-8'><title>Masked-face checkpoint outputs</title>",
              "<style>body{font:16px system-ui;max-width:1100px;margin:40px auto;padding:0 24px;color:#172033}img{max-width:100%}pre{white-space:pre-wrap;background:#f1f5f9;padding:18px}figure{margin:30px 0}h2{margin-top:45px}</style>",
              "<h1>Masked-face verification: checkpoint evidence</h1>",
              "<p>Review scaffold. Add team, proposal changes, verified provenance and interpretation; prepare the final 3-4 page IEEE/ACM PDF separately.</p>",
              "<h2>I. Problem statement and motivation</h2>",
              "<p>Test the feasibility of verifying a claimed identity when a probe face is masked, using an unmasked reference. False acceptance can permit unauthorized access; false rejection can deny a legitimate user. Compare NM with MM and NN where sufficient images exist.</p>",
              "<p>Team action: state project nature, security setting and any scope changes since the proposal in a different text color.</p>",
              "<h2>II. Data engineering</h2>", "<h3>Supplied provenance metadata (verify before submission)</h3>",
              "<pre>" + escape(json.dumps(metadata, indent=2)) + "</pre>",
              "<h3>Measured dataset summary</h3><pre>" + escape(json.dumps(summary, indent=2)) + "</pre>",
              "<p>EXIF orientation, strict RGB decoding, minimum-size validation, configured 112x112 preprocessing, exact-duplicate quarantine, and identity-disjoint splits are recorded in manifest.csv. Sessions, demographics and live/spoof labels are unknown.</p>",
              "<h2>III. Exploratory data analysis</h2>"]
    
    for path in sorted((out / "figures").glob("0*.png")):
        blocks.append(f"<figure><img src='figures/{escape(path.name)}' alt='{escape(path.stem)}'><figcaption>{escape(CAPTIONS.get(path.stem, path.stem))}</figcaption></figure>")
    
    blocks.append("<h2>IV. Baseline implementation and preliminary results</h2>")
    
    if result:
        blocks.append("<pre>" + escape(json.dumps(result, indent=2)) + "</pre>")
        blocks.append("<p>Every operating rate includes counts. EER uses interpolation; inspect threshold CSVs for realizable rates. A zero observed FAR does not establish zero population risk, particularly when the impostor count is small. These custom sampled-pair results are not directly comparable to the paper's published benchmark numbers.</p>")
    
        for path in sorted((out / "figures").glob("*.png")):
            if not path.name.startswith("0"):
                blocks.append(f"<figure><img src='figures/{escape(path.name)}' alt='{escape(path.stem)}'><figcaption>{escape(CAPTIONS.get(path.stem, path.stem))}</figcaption></figure>")
    
    else:
        blocks.append("<p>Baseline has not been run. Supply the upstream pretrained MaskInv checkpoint and execute the baseline command in README.md. No performance numbers are fabricated.</p>")
    
    
    blocks.extend(["<h2>Reproducibility and references</h2>", 
                   "<p>See run_config.json, environment.json, manifest.csv, pair CSVs, model hashes and source_snapshot.py. Commit the reviewed code and record its Git commit.</p>",
                   "<p>Huber et al., Mask-invariant Face Recognition through Template-level Knowledge Distillation, FG 2021, DOI: 10.1109/FG52635.2021.9667081. <a href='https://github.com/fdbtrs/Masked-Face-Recognition-KD'>Official repository</a>.</p></html>"])
    
    (out / "report.html").write_text("\n".join(blocks), encoding="utf-8")
