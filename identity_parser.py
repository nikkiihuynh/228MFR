"""Input schema, identity parsing, and structure-only inventory"""

# region: imports
import re
import pandas as pd

from pathlib import Path
from utils import *
# endregion

def canonical_identity(origin: str, folder: str, aliases: dict) -> str:
    """Apply explicit aliases first, then the documented verification-name rule.

    '00_0001_tankai_07' -> 'tankai'. Prefix/suffix meanings are NOT inferred.
    """
    
    if (origin, folder) in aliases:
        return aliases[(origin, folder)]
    
    match = re.fullmatch(r"\d+_\d+_(.+)_\d+", folder) if origin == "verification" else None
    
    return (match.group(1) if match else folder).strip().casefold()


def read_aliases(path: Path | None) -> dict:
    """Read origin,folder,identity CSV; reject ambiguous mappings."""
    
    if path is None:
        return {}
    
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    
    if not {"origin", "folder", "identity"}.issubset(frame):
        raise ValueError("Alias CSV needs origin,folder,identity columns")
    
    result = {}
    
    for row in frame.itertuples():
    
        key = (row.origin, row.folder)
        identity = row.identity.strip().casefold()
    
        if row.origin not in {"train", "verification"} or not identity:
            raise ValueError(f"Invalid identity alias: {key}")
    
        if key in result and result[key] != identity:
            raise ValueError(f"Conflicting alias: {key}")
    
        result[key] = identity
    
    return result


def structure_inventory(path: Path, out: Path, aliases: dict) -> dict:
    """Parse Windows TREE /F text without assuming its filenames are decodable.

    Counts are listing-derived, NOT counts of valid images. Empty directories are
    included. The live image audit remains authoritative for all real results.
    """
    
    stack: list[str] = []
    records = []
    folders = []
    
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
    
        match = re.match(r"^(.*?)[+\\]---(.*)$", line)
    
        if match:
    
            depth = len(match.group(1)) // 4
            stack = stack[:depth] + [match.group(2)]
    
            if depth == 2 and stack[0] in {"train", "verification"}:
                folders.append({"origin": stack[0], 
                                "branch": stack[1], 
                                "folder": stack[2],
                                "identity": canonical_identity(stack[0], stack[2], aliases)})
    
        else:
    
            name = line.strip(" |\t")
    
            if len(stack) == 3 and Path(name).suffix.lower() in IMAGE_EXTENSIONS:
                records.append({"origin": stack[0], 
                                "branch": stack[1], 
                                "folder": stack[2],
                                "condition": "unmasked" if (stack[1] == "unmasked" or Path(name).stem.casefold() == "unmasked") else "masked"})
    
    f = pd.DataFrame(folders)
    r = pd.DataFrame(records)
    
    if f.empty or r.empty:
        raise ValueError("No recognized TREE /F dataset structure found")
    
    train = set(f.loc[f.origin == "train", "identity"])
    verify = set(f.loc[f.origin == "verification", "identity"])
    result = {"source": str(path), 
              "evidence": "directory listing only; image content not available",
              "image_entries": r.groupby(["origin", "branch"]).size().to_dict(),
              "folder_counts": f.groupby(["origin", "branch"]).size().to_dict(),
              "train_identity_names": len(train), 
              "verification_identity_names": len(verify),
              "provisional_overlapping_identity_names": sorted(train & verify),
              "decoding_warning": "Replacement characters may occur in legacy Windows filenames."}
    
    # JSON object keys must be strings, whereas groupby creates tuple keys.
    for key in ["image_entries", "folder_counts"]:
        result[key] = {"/".join(k): int(v) for k, v in result[key].items()}
    
    out.mkdir(parents=True, exist_ok=True)
    
    write_json(out / "structure_inventory.json", result)
    f.to_csv(out / "structure_identity_mapping.csv", index=False)
    
    return result


def scan_dataset(root: Path, aliases: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load exactly train/{masked,unmasked}/ID and verification/masked_whn/ID.

    Numbered verification files are assumed masked; 'unmasked.*' is unmasked.
    Unknown files and empty folders are logged, never silently counted as images.
    Unicode paths are preserved; basenames are never used as unique identifiers.
    """
    
    rows, issues = [], []
    branches = [("train", "masked", root / "train" / "masked"),
                ("train", "unmasked", root / "train" / "unmasked"),
                ("verification", None, root / "verification" / "masked_whn")]
    
    for origin, branch_condition, branch in branches:
    
        if not branch.is_dir():
            raise ValueError(f"Required directory missing: {branch}")
    
        for folder in sorted(branch.iterdir()):
    
            if not folder.is_dir():
                issues.append({"path": folder.relative_to(root).as_posix(), "issue": "unexpected_branch_file"})
                continue
    
            files = sorted(folder.iterdir())
            found = 0
    
            for path in files:
    
                rel = path.relative_to(root).as_posix()
    
                if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                    issues.append({"path": rel, "issue": "unsupported_file_or_nested_directory"})
                    continue
    
                condition = branch_condition or ("unmasked" if path.stem.casefold() == "unmasked" else "masked")
                rows.append({"sample_id": hashlib.sha256(rel.encode("utf-8")).hexdigest()[:24],
                             "relative_path": rel, 
                             "origin": origin, 
                             "folder": folder.name,
                             "identity": canonical_identity(origin, folder.name, aliases),
                             "condition": condition, 
                             "session": "unknown", 
                             "extension": path.suffix.lower()})
                found += 1
            
            if not found:
                issues.append({"path": folder.relative_to(root).as_posix(), "issue": "empty_identity_folder"})
    
    if not rows:
        raise ValueError("Dataset contains no supported image files")
    
    return pd.DataFrame(rows), pd.DataFrame(issues, columns=["path", "issue"])
