"""Count-backed metrics, calibration-only operating points, and ROC/EER"""

# region: imports
import math
import pandas as pd

from pathlib import Path
from sklearn.metrics import auc, roc_curve
from utils import *
# endregion

def threshold_table(labels: np.ndarray, scores: np.ndarray) -> pd.DataFrame:
    """All ROC thresholds with their integer counts and corresponding FAR/FRR."""
    
    scores = np.asarray(scores, dtype=np.float64)
    
    if set(np.unique(labels)) != {0, 1}:
        raise ValueError("Threshold analysis requires both genuine and impostor pairs")
    
    far, tpr, thresholds = roc_curve(labels, scores, drop_intermediate=False)
    thresholds = np.where(np.isfinite(thresholds), thresholds, np.nextafter(float(scores.max()), math.inf))
    n_genuine, n_impostor = int((labels == 1).sum()), int((labels == 0).sum())
    
    false_accept = np.rint(far * n_impostor).astype(int)
    true_accept = np.rint(tpr * n_genuine).astype(int)
    
    return pd.DataFrame({"threshold": thresholds, 
                         "false_accept": false_accept,
                         "impostor_count": n_impostor, 
                         "false_reject": n_genuine - true_accept,
                         "genuine_count": n_genuine, 
                         "FAR": far, 
                         "FRR": 1.0 - tpr, 
                         "TAR": tpr})


def eer_summary(table: pd.DataFrame) -> dict:
    """Linearly interpolate ROC crossing; also expose closest realizable point.

    Interpolated EER is a descriptive curve statistic, not a deployable threshold.
    A deterministic threshold can only achieve one of the empirical table rows.
    """
    
    difference = table.FAR.to_numpy() - table.FRR.to_numpy()
    closest = int(np.argmin(np.abs(difference)))
    crossings = np.flatnonzero(difference >= 0)
    right = int(crossings[0])
    
    if right == 0 or difference[right] == 0:
        value = float(table.FAR.iloc[right])
    else:
        left = right - 1
        weight = -difference[left] / (difference[right] - difference[left])
        value = float(table.FAR.iloc[left] + weight * (table.FAR.iloc[right] - table.FAR.iloc[left]))
    
    return {"interpolated_EER": value, 
            "closest_empirical_threshold": float(table.threshold.iloc[closest]),
            "closest_empirical_FAR": float(table.FAR.iloc[closest]), 
            "closest_empirical_FRR": float(table.FRR.iloc[closest]),
            "genuine_count": int(table.genuine_count.iloc[0]), 
            "impostor_count": int(table.impostor_count.iloc[0]),
            "interpretation": "Interpolated curve statistic; see threshold CSV for integer-count realizable points."}


def select_threshold(calibration: pd.DataFrame, target_far: float) -> float:
    """Choose best calibration TAR subject to empirical FAR <= the requested rate.

    ROC rows are ordered by decreasing threshold. argmax resolves ties toward the
    most conservative threshold. Reject-all is allowed when evidence is limited.
    """
    
    eligible = calibration[calibration.FAR <= target_far + 1e-15]
    best = int(np.argmax(eligible.TAR.to_numpy()))
    
    return float(eligible.threshold.iloc[best])


def metrics_at_threshold(pairs: pd.DataFrame, threshold: float) -> dict:
    """Return numerator/denominator for EVERY reported empirical rate."""
    
    labels = pairs.genuine.to_numpy(dtype=int)
    accept = pairs.score.to_numpy(dtype=np.float64) >= threshold
    
    tp = int(((labels == 1) & accept).sum())
    fn = int(((labels == 1) & ~accept).sum())
    fp = int(((labels == 0) & accept).sum())
    tn = int(((labels == 0) & ~accept).sum())
    
    def rate(numerator, denominator):
        return {
            "value": numerator / denominator if denominator else None,
            "numerator": numerator, 
            "denominator": denominator
        }
    
    return {
        "threshold": threshold, 
        "TP": tp, 
        "FN": fn, 
        "FP": fp, 
        "TN": tn,
        "FAR": rate(fp, fp + tn), 
        "FRR": rate(fn, fn + tp), 
        "TAR": rate(tp, fn + tp),
        "accuracy": rate(tp + tn, len(labels)), 
        "precision": rate(tp, tp + fp),
        "F1": rate(2 * tp, 2 * tp + fp + fn), 
        "specificity": rate(tn, tn + fp),
        "balanced_accuracy": {
            "value": 0.5 * (tp / (tp + fn) + tn / (tn + fp)),
            "components": [rate(tp, tp + fn), rate(tn, tn + fp)]
        }
    }


def error_analysis(pairs: pd.DataFrame, frame: pd.DataFrame, threshold: float, out: Path,
                   cache_root: Path, scenario: str) -> dict:
    """Export failures, macro identity FRR, quality bins, and inspectable examples.

    Quality hypotheses are descriptive, not established causes. Pair endpoints are
    dependent; no false precision from an independent-pair confidence interval.
    """
    
    lookup = frame.set_index("sample_id")
    
    detail = pairs.copy()
    detail["accepted"] = detail.score.to_numpy(dtype=np.float64) >= threshold
    detail["error"] = detail.accepted != detail.genuine.astype(bool)
    detail["error_type"] = np.where(~detail.error, "correct", np.where(detail.genuine == 1, "false_reject", "false_accept"))
    
    for endpoint in ["a", "b"]:
        for column in ["relative_path", "condition", "brightness", "sharpness", "contrast"]:
            detail[f"{column}_{endpoint}"] = detail[f"sample_{endpoint}"].map(lookup[column])
    
    detail.to_csv(out / f"{scenario}_test_predictions.csv", index=False)
    
    failures = detail[detail.error]
    failures.to_csv(out / f"{scenario}_errors.csv", index=False)
    
    genuine = detail[detail.genuine == 1]
    
    by_identity = genuine.groupby("identity_a").agg(false_rejects=("error", "sum"), genuine_pairs=("error", "size"))
    by_identity["FRR"] = by_identity.false_rejects / by_identity.genuine_pairs
    by_identity.to_csv(out / f"{scenario}_per_identity_FRR.csv")
    
    # Probe endpoint b defines bins. Fixed bins avoid post-hoc tuning from errors.
    detail["brightness_bin"] = pd.cut(detail.brightness_b, 
                                      bins=[-0.01, 0.25, 0.5, 0.75, 1.01], 
                                      labels=["dark", "lower-mid", "upper-mid", "bright"])
    
    by_quality = detail.groupby(["genuine", "brightness_bin"], observed=True).agg(errors=("error", "sum"), pairs=("error", "size"))
    by_quality["error_rate"] = by_quality.errors / by_quality.pairs
    by_quality.to_csv(out / f"{scenario}_errors_by_brightness.csv")
    
    
    # error quality plot
    fig, ax = plt.subplots(figsize=(8, 5))
    for label, name in [(0, "FAR (impostor)"), (1, "FRR (genuine)")]:
        if label in by_quality.index.get_level_values(0):
            part = by_quality.loc[label]
            ax.plot(part.index.astype(str), part.error_rate, marker="o", label=name)
    ax.set(title=f"{scenario}: errors by probe brightness", 
           xlabel="Probe mean intensity bin", 
           ylabel="Error rate (counts in CSV)", 
           ylim=(-0.02, 1.02))
    ax.legend()
    save_figure(fig, 
                out / "figures", 
                f"{scenario}_error_quality", 
                "Brightness-stratified errors suggest whether exposure may contribute to failures; this association is not a causal explanation.")
    
    
    if len(failures):
        
        # Show strongest mistaken matches and weakest mistaken genuine pairs.
        
        examples = pd.concat([failures[failures.genuine == 0].nlargest(3, "score"), failures[failures.genuine == 1].nsmallest(3, "score")])
        
        
        fig, axes = plt.subplots(len(examples), 2, figsize=(7, 2.7 * len(examples)), squeeze=False)
        for axes_row, row in zip(axes, examples.itertuples()):
            for ax, sid, endpoint in zip(axes_row, [row.sample_a, row.sample_b], ["A", "B"]):
                with Image.open(cache_root / lookup.loc[sid, "processed_path"]) as image:
                    ax.imshow(image)
                ax.set(title=f"{row.error_type}: {endpoint}; score={row.score:.3f}", 
                       xlabel="Pixel x", 
                       ylabel="Pixel y")
        save_figure(fig, 
                    out / "figures", 
                    f"{scenario}_error_examples", 
                    "High-score impostor acceptances and low-score genuine rejections provide concrete cases for manual label, pose, occlusion, and alignment review.")
    
    return {"false_accept_count": int(((detail.genuine == 0) & detail.error).sum()),
            "false_reject_count": int(((detail.genuine == 1) & detail.error).sum()),
            "macro_identity_FRR": {
                "value": float(by_identity.FRR.mean()),
                "sum_identity_FRR": float(by_identity.FRR.sum()), 
                "identity_count": len(by_identity)
            },
            "hypotheses_to_check": ["Occlusion may remove identity cues.", "Pose, exposure, and alignment errors may degrade similarity.", "Large genuine errors or strong impostor matches may reflect incorrect identity labels."],
            "causal_status": "Hypotheses only; inspect exported cases before drawing conclusions."}
