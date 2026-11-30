"""Generate a training, calibration, and test split on the dataset. 
Perform quality diagnostics.
"""

# region: imports
import numpy as np
import pandas as pd

from utils import *
# endregion

def assign_splits(frame: pd.DataFrame, seed: int, calibration_fraction: float) -> pd.DataFrame:
    """Purge train identities seen in verification; split verification by identity.

    Hold out all verification identities, even ones with rejected images. This
    prevents future restoration of a failed image from introducing hidden leakage.
    At least four usable verification identities are required for pair metrics.
    """
    
    frame = frame.copy()
    frame["split"] = "excluded"
    
    verification_ids = set(frame.loc[frame.origin == "verification", "identity"])
    
    train_ok = (frame.origin == "train") & (frame.status == "ok")
    
    overlap = train_ok & frame.identity.isin(verification_ids)
    
    frame.loc[overlap, ["status", "reason"]] = ["excluded", "train_identity_in_verification"]
    frame.loc[(frame.origin == "train") & (frame.status == "ok"), "split"] = "train"
    
    usable = sorted(frame.loc[(frame.origin == "verification") & (frame.status == "ok"), "identity"].unique())
    
    np.random.default_rng(seed).shuffle(usable)
    
    if len(usable) < 4:
        raise ValueError("Need >=4 usable verification identities for disjoint calibration/test pair sets")
    
    n_calibration = min(len(usable) - 2, max(2, round(len(usable) * calibration_fraction)))
    calibration = set(usable[:n_calibration])
    
    for identity in usable:
    
        select = (frame.origin == "verification") & (frame.status == "ok") & (frame.identity == identity)
        frame.loc[select, "split"] = "calibration" if identity in calibration else "test"
    
    assert_disjoint(frame)
    
    return frame


def assert_disjoint(frame: pd.DataFrame) -> None:
    """Fail immediately if any identity/hash occurs in two model partitions."""
    
    used = frame[frame.split != "excluded"]
    
    for column in ["identity", "file_sha256", "pixel_sha256", "processed_sha256"]:
        
        if column not in used:
            continue
        
        if (used.groupby(column).split.nunique() > 1).any():
            raise ValueError(f"Cross-split leakage detected by {column}")


def quality_tables(frame: pd.DataFrame, out: Path) -> dict:
    """Write missingness, IQR outliers and per-identity counts for the report."""
    
    frame.isna().sum().rename("missing_count").to_csv(out / "missing_values.csv")
    
    valid = frame[frame.status == "ok"]
    
    outliers = []
    
    for column in FEATURES:
    
        if column not in valid or valid[column].dropna().empty:
            continue
    
        q1, q3 = valid[column].quantile([0.25, 0.75])
        low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    
        for row in valid[(valid[column] < low) | (valid[column] > high)].itertuples():

            outliers.append({"sample_id": row.sample_id, 
                             "feature": column, 
                             "value": getattr(row, column), 
                             "lower": low, 
                             "upper": high})

    pd.DataFrame(outliers, columns=["sample_id", 
                                     "feature", 
                                     "value", 
                                     "lower", 
                                     "upper"]
                ).to_csv(out / "iqr_outliers.csv", index=False)

    counts = frame.groupby(["origin", "identity", "condition", "status", "split"]).size().rename("samples").reset_index()
    counts.to_csv(out / "identity_counts.csv", index=False)
    frame[["origin", "folder", "identity"]].drop_duplicates().sort_values(["identity", "origin"]).to_csv(out / "identity_mapping.csv", index=False)

    result = {"scanned_images": len(frame), 
              "status_counts": {str(k): int(v) for k, v in frame.status.value_counts().items()},
              "retained_split_counts": {}, 
              "sessions": "unknown", 
              "outlier_rows": len(outliers),
              "identity_names_are_provisional": True,
              "limitations": ["No demographic, session, spoof/live, or provenance labels inferred from faces or filenames.",
                              "Exact duplicate checks do not establish absence of near duplicates or mislabeled identities.",
                              "Pretrained-model training identities may overlap this dataset; their overlap is unknown."]}
    
    for split, group in frame[frame.split != "excluded"].groupby("split"):
        result["retained_split_counts"][split] = {"images": len(group), 
                                                  "identities": int(group.identity.nunique()),
                                                  "conditions": {str(k): int(v) for k, v in group.condition.value_counts().items()}}
    
    write_json(out / "data_summary.json", result)
    
    return result
