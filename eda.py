"""Exploratory data analysis: quality distributions, feature relationships, balance and examples"""

# region: imports
import pandas as pd

from utils import *
# endregion

def run_eda(frame: pd.DataFrame, out: Path, seed: int) -> None:
    """Produce report figures without fitting or tuning anything on test labels.

    Descriptive test EDA is allowed; its inspection must not lead to retuning the
    chosen threshold. Mask state is categorical; identity codes are NOT correlated
    as arbitrary numbers. Color-grouped scatter plots show label relationships.
    """
    
    figures = out / "figures"
    
    # Raw readable images, including later exclusions, reveal selection effects.
    raw = frame[frame.brightness.notna()].copy() if "brightness" in frame else pd.DataFrame()
    
    if raw.empty:
        raise ValueError("No readable images for EDA")
    
    palette = {"masked": "#d97706", "unmasked": "#2563eb"}
    numeric = ["brightness", "contrast", "entropy", "sharpness", "width", "height"]
    

    # univariate histograms

    fig, axes = plt.subplots(2, 3, figsize=(13, 7))
    for ax, feature in zip(axes.ravel(), numeric):
        for condition, color in palette.items():
            values = raw.loc[raw.condition == condition, feature]
            if len(values):
                ax.hist(values, 
                        bins=35, 
                        density=True, 
                        alpha=0.5, 
                        color=color, 
                        label=condition)
        ax.set(title=f"Original {feature} distribution", 
               xlabel=feature, 
               ylabel="Density")
        ax.legend(fontsize=8)
    save_figure(fig, 
                figures, 
                "01_univariate_histograms", 
                "Compare masked and unmasked image statistics to identify quality and resolution shifts before exclusions.")
    

    # quality boxplots

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, feature in zip(axes.ravel(), numeric[:4]):
        groups = [raw.loc[raw.condition == c, feature].dropna() for c in palette]
        ax.boxplot(groups, 
                   tick_labels=list(palette), 
                   showfliers=False)
        ax.set(title=f"{feature} by mask state", 
               xlabel="Mask state", 
               ylabel=feature)
    save_figure(fig, 
                figures, 
                "02_quality_boxplots", 
                "Boxes show medians and spread by mask state; extreme points are listed separately in the IQR outlier audit.")
    

    # Pearson correlation

    corr = raw[FEATURES].corr()
    fig, ax = plt.subplots(figsize=(10, 8))
    artist = ax.imshow(corr.fillna(0), vmin=-1, vmax=1, cmap="coolwarm")
    ax.set(xticks=range(len(FEATURES)), 
           yticks=range(len(FEATURES)), 
           xticklabels=FEATURES, 
           yticklabels=FEATURES,
           title="Image-statistic Pearson correlations", 
           xlabel="Image statistic", 
           ylabel="Image statistic")
    plt.setp(ax.get_xticklabels(), rotation=50, ha="right")
    fig.colorbar(artist, ax=ax, label="Pearson r (constant-feature cells shown as 0)")
    corr.to_csv(out / "feature_correlations.csv")
    save_figure(fig, figures, "03_correlations", "Correlations expose redundant image statistics; constant-feature correlations are undefined in the CSV and rendered as zero.")
    
    
    # bivariate scatter

    sample = raw.sample(min(5000, len(raw)), random_state=seed)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for condition, color in palette.items():
        group = sample[sample.condition == condition]
        axes[0].scatter(group.brightness, 
                        group.sharpness, 
                        s=9, 
                        alpha=0.4, 
                        c=color, 
                        label=condition)
        axes[1].scatter(group.width, 
                        group.height, 
                        s=9, 
                        alpha=0.4, 
                        c=color, 
                        label=condition)
    axes[0].set(title="Brightness versus sharpness", 
                xlabel="Mean gray intensity [0,1]", 
                ylabel="112x112 Laplacian variance")
    axes[1].set(title="Original image geometry", 
                xlabel="Width (pixels)", 
                ylabel="Height (pixels)")
    for ax in axes:
        ax.legend()
    save_figure(fig, 
                figures, 
                "04_bivariate_scatter", 
                "A fixed-seed sample of at most 5,000 images relates quality and geometry to mask labels without treating identity IDs as numeric features.")
    
    
    # class balance

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))
    frame.groupby(["origin", "condition"]).size().unstack(fill_value=0).plot.bar(ax=axes[0], color=palette)
    axes[0].set(title="Input mask balance", xlabel="Original partition", ylabel="Image count")
    per_id = frame.groupby(["origin", "identity"]).size()
    for origin in ["train", "verification"]:
        if origin in per_id.index.get_level_values(0):
            axes[1].hist(per_id.loc[origin], bins=30, alpha=0.5, label=origin)
    axes[1].set(title="Samples per identity", 
                xlabel="Images per identity", 
                ylabel="Identity count")
    axes[1].legend()
    frame.groupby(["split", "condition"]).size().unstack(fill_value=0).plot.bar(ax=axes[2], color=palette)
    axes[2].set(title="Retained and excluded images", 
                xlabel="Assigned partition", 
                ylabel="Image count")
    save_figure(fig, 
                figures, 
                "05_class_balance", 
                "Imbalance motivates capped genuine pairs per identity, balanced impostor sampling, and macro identity error rates rather than image oversampling.")
    

    # cleaning and overlap

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    status = frame.status.value_counts()
    axes[0].bar(status.index, status.values, color="#64748b")
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].set(title="Preprocessing disposition", 
                xlabel="Audit status", 
                ylabel="Image count")
    overlap_sets = [set(frame.loc[frame.origin == o, "identity"]) for o in ["train", "verification"]]
    values = [len(overlap_sets[0] - overlap_sets[1]), len(overlap_sets[0] & overlap_sets[1]), len(overlap_sets[1] - overlap_sets[0])]
    axes[1].bar(["Train only", "Overlap", "Verification only"], values, color=["#2563eb", "#dc2626", "#16a34a"])
    axes[1].set(title="Provisional identity overlap", 
                xlabel="Identity membership before purge", 
                ylabel="Identity count")
    save_figure(fig, 
                figures, 
                "06_cleaning_and_overlap", 
                "Training identities that also occur in verification are excluded before fitting any reduction or selecting thresholds.")
    

    # preprocessing examples, if selected
    
    examples = frame[(frame.status == "ok") & (frame.processed_path != "")]
    
    if len(examples):
        examples = examples.sample(min(8, len(examples)), random_state=seed)
        fig, axes = plt.subplots(len(examples), 2, figsize=(7, max(4, 2.4 * len(examples))), squeeze=False)
        root = Path(json.loads((out / "run_config.json").read_text())["dataset_root"])
        for axes_row, row in zip(axes, examples.itertuples()):
            with Image.open(root / row.relative_path) as original:
                axes_row[0].imshow(ImageOps.exif_transpose(original).convert("RGB"))
            with Image.open(out / row.processed_path) as transformed:
                axes_row[1].imshow(transformed)
            for ax, title in zip(axes_row, [f"Original: {row.condition}", "Processed 112x112"]):
                ax.set(title=title, xlabel="Pixel x", ylabel="Pixel y")
        save_figure(fig, 
                    figures, 
                    "07_preprocessing_examples", 
                    "Original and processed samples make cropping, padding, and alignment artifacts inspectable before baseline evaluation.")
