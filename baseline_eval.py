"""Baseline metric plots and held-out pairs eval."""

# region: imports
from baseline_embeddings import *
from pair_select import *
from metrics import *
from utils import *
# endregion

def baseline_figures(cal: pd.DataFrame, test: pd.DataFrame, ctable: pd.DataFrame, ttable: pd.DataFrame,
                     threshold: float, metrics: dict, scenario: str, out: Path) -> None:
    """Score separation, ROC, FAR/FRR thresholds, confusion matrix, pair balance."""
    
    figures = out / "figures"

    # score distributions for calibration and test
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, pairs, name in zip(axes, [cal, test], ["Calibration", "Test"]):
        for label, color, title in [(0, "#dc2626", "Impostor"), (1, "#16a34a", "Genuine")]:
            ax.hist(pairs.loc[pairs.genuine == label, "score"], 
                    bins=30, 
                    alpha=0.5, 
                    density=True, 
                    color=color, 
                    label=title)
        ax.axvline(threshold, 
                   color="black", 
                   linestyle="--", 
                   label="Frozen threshold")
        ax.set(title=f"{scenario}: {name} cosine scores", 
               xlabel="Cosine similarity", 
               ylabel="Density")
        ax.legend(fontsize=8)
    save_figure(fig, 
                figures, 
                f"{scenario}_score_distributions", 
                "Greater genuine/impostor separation makes verification easier; the marked operating threshold is selected only on calibration identities.")
    
    
    # ROC for calibration and test
    fig, ax = plt.subplots(figsize=(7, 5))
    for table, name in [(ctable, "Calibration"), (ttable, "Test")]:
        ax.plot(table.FAR, table.TAR, label=f"{name}, AUC={auc(table.FAR, table.TAR):.3f}")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.scatter(metrics["FAR"]["value"], 
               metrics["TAR"]["value"], 
               c="black", 
               label="Test at frozen threshold", 
               zorder=4)
    ax.set(title=f"{scenario}: verification ROC", 
           xlabel="False acceptance rate", 
           ylabel="True acceptance rate")
    ax.legend()
    save_figure(fig, 
                figures, 
                f"{scenario}_roc", 
                "The ROC displays discrimination while the marked test point evaluates the calibration-selected security operating point.")
    
    # FAR/FRR for calibration and test
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, table, name in zip(axes, [ctable, ttable], ["Calibration", "Test diagnostic"]):
        ax.plot(table.threshold, table.FAR, label="FAR")
        ax.plot(table.threshold, table.FRR, label="FRR")
        ax.axvline(threshold, 
                   color="black", 
                   linestyle="--", 
                   label="Frozen threshold")
        ax.set(title=f"{scenario}: {name} threshold tradeoff", 
               xlabel="Cosine acceptance threshold", 
               ylabel="Error rate")
        ax.legend()
    save_figure(fig, 
                figures, 
                f"{scenario}_far_frr", 
                "Raising the acceptance threshold trades fewer false acceptances for more false rejections; test curves are diagnostic and never used for threshold choice.")
    
    
    # confusion matrices and class balance
    fig, axes = plt.subplots(1, 2, figsize=(11, 5))
    matrix = np.array([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]])
    axes[0].imshow(matrix, cmap="Blues")
    
    for (r, c), count in np.ndenumerate(matrix):
        axes[0].text(c, r, str(count), ha="center", va="center", color="black", bbox={"facecolor": "white", "alpha": 0.7, "edgecolor": "none"})
    
    axes[0].set(title=f"{scenario}: test confusion counts", 
                xticks=[0, 1], 
                yticks=[0, 1], 
                xticklabels=["Reject", "Accept"],
                yticklabels=["Impostor", "Genuine"], 
                xlabel="Decision", 
                ylabel="Ground truth")
    
    counts = pd.DataFrame(
        {
            "Calibration": cal.genuine.value_counts(), 
            "Test": test.genuine.value_counts()
        }
    ).fillna(0)

    counts.index = ["Impostor" if i == 0 else "Genuine" for i in counts.index]
    counts.plot.bar(ax=axes[1])
    axes[1].set(title=f"{scenario}: verification class balance", 
                xlabel="Pair ground truth", 
                ylabel="Pair count")
    save_figure(fig,
                figures, 
                f"{scenario}_confusion_and_balance", 
                "Integer confusion counts and pair class counts support every rate; balanced sampled pairs do not imply real-world genuine/impostor prevalence.")


def evaluate_baseline(frame: pd.DataFrame, out: Path, args) -> dict:
    """Extract requested features, freeze thresholds, then evaluate held-out pairs."""
    
    if args.baseline == "maskinv":
        samples, embeddings, provenance = maskinv_embeddings(frame, out, args)
    elif args.baseline == "pixel-pca":
        samples, embeddings, provenance = pixel_pca_embeddings(frame, out, args)
    else:
        return {}
    
    np.savez_compressed(out / "embeddings.npz", sample_ids=samples.sample_id.to_numpy(dtype=str), embeddings=embeddings)
    
    result = {
        "provenance": provenance, 
        "seed": args.seed, 
        "target_calibration_FAR": args.target_far,
        "threshold_rationale": "Maximize empirical calibration TAR while FAR is at or below the requested budget; freeze before testing.",
        "pair_dependence": "Pairs share identities/images; rate denominators are pair counts, not independent people.",
        "scope": "Within-dataset transfer evaluation, not reproduction of the paper benchmark or KD training.",
        "scenarios": {}
    }

    for scenario_number, scenario in enumerate(args.scenarios):
    
        pair_sets, tables, diagnostics = {}, {}, []
    
        for number, split in enumerate(["calibration", "test"]):
    
            pairs, diagnostic = sample_pairs(frame, 
                                             split, 
                                             scenario, 
                                             args.seed + 100 * scenario_number + number,
                                             args.pairs_per_identity, 
                                             args.max_pairs_per_class)
            
            diagnostics.append(diagnostic)
            pairs.to_csv(out / f"{scenario}_{split}_pairs.csv", index=False)
            
            if pairs.empty or pairs.genuine.nunique() != 2:
                break
            
            scored = attach_scores(pairs, samples, embeddings)
            scored.to_csv(out / f"{scenario}_{split}_scores.csv", index=False)
            pair_sets[split] = scored
            tables[split] = threshold_table(scored.genuine.to_numpy(), scored.score.to_numpy())
            tables[split].to_csv(out / f"{scenario}_{split}_thresholds.csv", index=False)
        
        if len(pair_sets) != 2:
            result["scenarios"][scenario] = {"status": "unavailable", "reason": "Insufficient distinct genuine/impostor pairs in calibration or test.", "pair_diagnostics": diagnostics}
            LOGGER.warning("Skipping %s: insufficient pairs; NN usually has one reference per identity", scenario)
            continue
        
        threshold = select_threshold(tables["calibration"], args.target_far)
        metrics = {split: metrics_at_threshold(pairs, threshold) for split, pairs in pair_sets.items()}
        
        scenario_result = {"status": "evaluated", 
                           "pair_diagnostics": diagnostics,
                           "calibration_operating_point": metrics["calibration"], 
                           "test_at_frozen_threshold": metrics["test"],
                           "calibration_EER": eer_summary(tables["calibration"]), 
                           "test_EER_diagnostic": eer_summary(tables["test"]),
                           "ROC_AUC": {split: {"value": float(auc(table.FAR, table.TAR)),
                                               "genuine_count": int(table.genuine_count.iloc[0]),
                                               "impostor_count": int(table.impostor_count.iloc[0])}
                                       for split, table in tables.items()},
                           "FAR_resolution": {split: 1.0 / int(table.impostor_count.iloc[0]) for split, table in tables.items()}}
        
        scenario_result["error_analysis"] = error_analysis(pair_sets["test"], frame, threshold, out, args.cache_root, scenario)
        
        baseline_figures(pair_sets["calibration"], pair_sets["test"], tables["calibration"], tables["test"], threshold, metrics["test"], scenario, out)
        
        result["scenarios"][scenario] = scenario_result
    
    write_json(out / "baseline_results.json", result)
    
    if not any(item["status"] == "evaluated" for item in result["scenarios"].values()):
        raise ValueError("No scenario could be evaluated; inspect baseline_results.json and pair coverage")
    
    return result
