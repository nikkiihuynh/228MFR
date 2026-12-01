"""Deterministic, bounded, identity-balanced verification-pair sampling"""

# region: imports
import itertools
import pandas as pd
from utils import *
from data_split import *
# endregion

# added 11/28
def reuse_train_overlap_for_eval(frame: pd.DataFrame, mode: str, max_per_identity: int = 0) -> pd.DataFrame:
    """ For evaluation only, allow train identities that overlap with verification to be used for evaluation. 
    The models are frozen and pretrained, so nothing is fitted on these images and reusing them as extra 
    evaluation samples is not training leakage. Each reused image joins calibration / test split of its 
    verification identity, so assert_disjoint still holds. mode 'unmasked' adds only unmasked photos
    (enables NN) and 'all' adds both.
    """
    
    if mode == "none":
        return frame
    
    frame = frame.copy()
    
    if "source" not in frame:
        frame["source"] = frame["origin"]
    
    verification = frame[(frame.origin == "verification") & frame.split.isin(["calibration", "test"])]
    identity_split = verification.groupby("identity").split.first()
    wanted = ((frame.origin == "train") & (frame.reason == "train_identity_in_verification"))
    
    if mode == "unmasked":
        wanted &= frame.condition == "unmasked"
    
    if max_per_identity > 0: # bound CNN inference time -- keep a stable subset per identity and condition
        keep = frame[wanted].sort_values("sample_id").groupby(["identity", "condition"]).head(max_per_identity).index
        wanted = wanted & frame.index.isin(keep)
    
    frame.loc[wanted, "split"] = frame.loc[wanted, "identity"].map(identity_split)
    frame.loc[wanted, ["status", "reason", "source"]] = ["ok", "reused_train_for_eval_only", "train_reused"]
    
    assert_disjoint(frame)
    
    return frame

def sample_pairs(frame: pd.DataFrame, split: str, scenario: str, seed: int,
                 per_identity: int, maximum: int) -> tuple[pd.DataFrame, dict]:
    """Create capped genuine and balanced impostor pairs without quadratic lists.

    Identity is the verification label: same=1, different=0. Mask state defines
    NM/MM/NN conditions, not the identity target. Genuine candidates are sampled
    per identity; impostor identities are drawn uniformly from eligible pools.
    Pairs may share endpoints, so these are not independent statistical trials.
    """
    
    rng = np.random.default_rng(seed)
    a_condition, b_condition = CONDITIONS[scenario]
    rows = frame[frame.split == split]
    pools = {}
    
    for identity, group in rows.groupby("identity", sort=True):
        pools[identity] = {c: sorted(group.loc[group.condition == c, "sample_id"]) for c in ["masked", "unmasked"]}
    
    genuine = []
    
    for identity, pool in sorted(pools.items()):
        
        left, right = pool[a_condition], pool[b_condition]
        same_condition = a_condition == b_condition
        possible = len(left) * (len(left) - 1) // 2 if same_condition else len(left) * len(right)
        target = min(possible, per_identity)
        selected = set()
        
        if possible <= per_identity:
        
            selected = set(itertools.combinations(left, 2)) if same_condition else set(itertools.product(left, right))
        
        else:
        
            # Only O(per_identity) storage, even for identities with many photos.
            for _ in range(max(100, target * 50)):
        
                if len(selected) >= target:
                    break
        
                a, b = left[int(rng.integers(len(left)))], right[int(rng.integers(len(right)))]
        
                if a == b:
                    continue
        
                selected.add(tuple(sorted((a, b))) if same_condition else (a, b))
        
        genuine.extend((a, b, 1) for a, b in sorted(selected))
    
    if len(genuine) > maximum:
    
        indices = rng.choice(len(genuine), size=maximum, replace=False)
        genuine = [genuine[i] for i in sorted(indices)]
    
    a_ids = [i for i in sorted(pools) if pools[i][a_condition]]
    b_ids = [i for i in sorted(pools) if pools[i][b_condition]]
    impostors = set()
    target = len(genuine)
    
    for _ in range(max(100, target * 100)):
        
        if len(impostors) >= target or not a_ids or not b_ids:
            break
        
        ai, bi = a_ids[int(rng.integers(len(a_ids)))], b_ids[int(rng.integers(len(b_ids)))]
        
        if ai == bi:
            continue
        
        a = pools[ai][a_condition][int(rng.integers(len(pools[ai][a_condition])))]
        b = pools[bi][b_condition][int(rng.integers(len(pools[bi][b_condition])))]
        impostors.add(tuple(sorted((a, b))) if a_condition == b_condition else (a, b))
    
    # Downsample genuine if the available impostor space is smaller. Report it.
    positives_before_balance = len(genuine)
    
    if len(impostors) < len(genuine):
        indices = rng.choice(len(genuine), size=len(impostors), replace=False)
        genuine = [genuine[i] for i in sorted(indices)]
    
    pairs = genuine + [(a, b, 0) for a, b in sorted(impostors)]
    rng.shuffle(pairs)
    result = pd.DataFrame(pairs, columns=["sample_a", "sample_b", "genuine"])
    lookup = frame.set_index("sample_id")
    
    for endpoint in ["a", "b"]:
        result[f"identity_{endpoint}"] = result[f"sample_{endpoint}"].map(lookup.identity)
    
    result["split"], result["scenario"] = split, scenario
    
    diagnostics = {"split": split, 
                   "scenario": scenario, 
                   "genuine": len(genuine), 
                   "impostor": len(impostors),
                   "genuine_before_final_balance": positives_before_balance,
                   "genuine_identity_count": int(result.loc[result.genuine == 1, 
                   "identity_a"].nunique()),
                   "total_split_identities": len(pools), 
                   "pairs_per_identity_cap": per_identity,
                   "requested_per_class_cap": maximum,
                   "protocol": "custom fixed-seed pairs; NOT the supplied masked_pairs.txt benchmark protocol"}
    
    return result, diagnostics


def attach_scores(pairs: pd.DataFrame, samples: pd.DataFrame, embeddings: np.ndarray) -> pd.DataFrame:
    """Cosine similarity of unit embeddings, with vectorized O(number of pairs) work."""
    
    index = {sid: i for i, sid in enumerate(samples.sample_id)}
    a = [index[sid] for sid in pairs.sample_a]
    b = [index[sid] for sid in pairs.sample_b]
    
    result = pairs.copy()
    result["score"] = np.clip(np.einsum("ij,ij->i", embeddings[a], embeddings[b]).astype(np.float64), -1.0, 1.0)
    
    return result
