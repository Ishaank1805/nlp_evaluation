"""
Step 4: Correlation Analysis — Human vs. Automatic Metrics (MT)
================================================================
Requirements:
    pip install pandas numpy scipy matplotlib seaborn
"""

import os
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
import warnings
warnings.filterwarnings("ignore")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns
    HAS_PLOT = True
except ImportError:
    HAS_PLOT = False
    print("matplotlib/seaborn not found — skipping plots.")

OUTPUT_DIR = "outputs"
HUMAN_CRITERIA = ["fluency", "adequacy", "terminology"]
AUTO_METRICS = ["bleu", "chrf", "ter", "meteor", "bertscore_f1"]
METRIC_LABELS = ["BLEU", "chrF", "TER", "METEOR", "BERTScore"]
# NOTE: TER is an error metric (lower = better), so we expect negative correlations


def load_data():
    human_path = os.path.join(OUTPUT_DIR, "human_scores_per_summary.csv")
    auto_path = os.path.join(OUTPUT_DIR, "automatic_scores.csv")

    if not os.path.exists(human_path):
        print(f"ERROR: {human_path} not found. Run step3 process first.")
        return None, None
    if not os.path.exists(auto_path):
        print(f"ERROR: {auto_path} not found. Run step2 first.")
        return None, None

    human_df = pd.read_csv(human_path)
    auto_df = pd.read_csv(auto_path)

    merged = human_df.merge(auto_df, on=["sentence_id", "model"], how="inner")
    print(f"Merged dataset: {len(merged)} sentence-level records")
    print(f"Models: {sorted(merged['model'].unique())}")
    print(f"Sentences: {merged['sentence_id'].nunique()}\n")

    model_avg = merged.groupby("model")[HUMAN_CRITERIA + AUTO_METRICS].mean()
    return merged, model_avg


def system_level_correlations(model_avg):
    print("=" * 70)
    print("SYSTEM-LEVEL CORRELATIONS (Pearson r, n={} models)".format(len(model_avg)))
    print("=" * 70)
    print(f"{'':20s}", end="")
    for ml in METRIC_LABELS:
        print(f"{ml:>12s}", end="")
    print()
    print("-" * 80)

    results = {}
    for crit in HUMAN_CRITERIA:
        print(f"{crit:20s}", end="")
        results[crit] = {}
        for metric, label in zip(AUTO_METRICS, METRIC_LABELS):
            r, pv = pearsonr(model_avg[crit], model_avg[metric])
            results[crit][label] = round(r, 3)
            sig = "*" if pv < 0.05 else " "
            print(f"{r:11.3f}{sig}", end="")
        print()

    print("\n* = p < 0.05")
    print("NOTE: TER is an error metric — negative correlation with human scores is expected.")
    return results


def summary_level_correlations(merged_df):
    print("\n" + "=" * 70)
    print("SENTENCE-LEVEL CORRELATIONS (Spearman rho, n={})".format(len(merged_df)))
    print("=" * 70)
    print(f"{'':20s}", end="")
    for ml in METRIC_LABELS:
        print(f"{ml:>12s}", end="")
    print()
    print("-" * 80)

    results = {}
    for crit in HUMAN_CRITERIA:
        print(f"{crit:20s}", end="")
        results[crit] = {}
        for metric, label in zip(AUTO_METRICS, METRIC_LABELS):
            rho, pv = spearmanr(merged_df[crit], merged_df[metric])
            results[crit][label] = round(rho, 3)
            sig = "***" if pv < 0.001 else "**" if pv < 0.01 else "*" if pv < 0.05 else " "
            print(f"{rho:9.3f}{sig:>3s}", end="")
        print()

    print("\n*** p<0.001  ** p<0.01  * p<0.05")
    print("NOTE: TER is an error metric — negative correlation is expected.")
    return results


def plot_heatmaps(sys_results, sum_results):
    if not HAS_PLOT:
        return
    fig, axes = plt.subplots(1, 2, figsize=(16, 5))

    for ax, results, title in [
        (axes[0], sys_results, "System-Level Pearson Correlations (EN→HI MT)"),
        (axes[1], sum_results, "Sentence-Level Spearman Correlations (EN→HI MT)"),
    ]:
        df = pd.DataFrame(results).T
        sns.heatmap(df, annot=True, fmt=".3f", cmap="RdYlGn",
                    vmin=-1.0, vmax=1.0, center=0,
                    ax=ax, cbar_kws={"label": "Correlation"}, linewidths=0.5)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.set_yticklabels(ax.get_yticklabels(), rotation=0)

    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "correlation_heatmaps.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"\nHeatmap saved to {path}")


def plot_scatter_grid(merged_df):
    if not HAS_PLOT:
        return
    fig, axes = plt.subplots(len(HUMAN_CRITERIA), len(AUTO_METRICS),
                              figsize=(20, 12), squeeze=False)
    colors = {"OPUS-MT": "#1f77b4", "NLLB": "#ff7f0e", "mBART-50": "#2ca02c", "M2M-100": "#d62728"}

    for i, crit in enumerate(HUMAN_CRITERIA):
        for j, (metric, label) in enumerate(zip(AUTO_METRICS, METRIC_LABELS)):
            ax = axes[i][j]
            for model in sorted(merged_df["model"].unique()):
                sub = merged_df[merged_df["model"] == model]
                ax.scatter(sub[metric], sub[crit], label=model, alpha=0.6, s=40,
                          color=colors.get(model, "gray"))
            rho, _ = spearmanr(merged_df[metric], merged_df[crit])
            ax.set_title(f"rho={rho:.2f}", fontsize=9)
            if i == len(HUMAN_CRITERIA) - 1:
                ax.set_xlabel(label, fontsize=10)
            if j == 0:
                ax.set_ylabel(crit.capitalize(), fontsize=10)
            if i == 0 and j == len(AUTO_METRICS) - 1:
                ax.legend(fontsize=7, loc="best")

    plt.suptitle("Human Criteria vs. Automatic Metrics — EN→HI Translation", fontsize=14, fontweight="bold")
    plt.tight_layout()
    path = os.path.join(OUTPUT_DIR, "scatter_grid.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    print(f"Scatter grid saved to {path}")


def model_ranking_comparison(model_avg):
    print("\n" + "=" * 70)
    print("MODEL RANKING COMPARISON")
    print("=" * 70)

    human_overall = model_avg[HUMAN_CRITERIA].mean(axis=1).sort_values(ascending=False)
    print("\nHuman ranking (overall):")
    for rank, (model, score) in enumerate(human_overall.items(), 1):
        print(f"  {rank}. {model:15s} ({score:.3f})")

    for metric, label in zip(AUTO_METRICS, METRIC_LABELS):
        ascending = True if metric == "ter" else False
        auto_rank = model_avg[metric].sort_values(ascending=ascending)
        if metric == "ter":
            auto_rank = auto_rank  # lower TER is better, already ascending
        human_order = list(human_overall.index)
        auto_order = list(auto_rank.index) if metric != "ter" else list(auto_rank.index)
        match = human_order == auto_order
        print(f"\n{label} ranking: {' > '.join(auto_order)}"
              f"  {'MATCHES human' if match else 'DIFFERS from human'}")


def discrepancy_analysis(merged_df):
    print("\n" + "=" * 70)
    print("DISCREPANCY ANALYSIS — Largest Human-Auto Disagreements")
    print("=" * 70)

    norm_df = merged_df.copy()
    for crit in HUMAN_CRITERIA:
        norm_df[f"{crit}_norm"] = (norm_df[crit] - 1) / 4

    # Adequacy vs BLEU
    norm_df["bleu_norm"] = norm_df["bleu"] / 100.0
    norm_df["adeq_bleu_gap"] = abs(norm_df["adequacy_norm"] - norm_df["bleu_norm"])

    print("\nTop 5 sentences where Adequacy and BLEU disagree most:")
    print("-" * 70)
    top = norm_df.nlargest(5, "adeq_bleu_gap")
    for _, row in top.iterrows():
        print(f"  Sent {int(row['sentence_id']):2d} | {row['model']:12s} | "
              f"Adequacy={row['adequacy']:.2f} | BLEU={row['bleu']:.1f} | "
              f"Gap={row['adeq_bleu_gap']:.3f}")

    # Fluency vs chrF
    norm_df["chrf_norm"] = norm_df["chrf"] / 100.0
    norm_df["flu_chrf_gap"] = abs(norm_df["fluency_norm"] - norm_df["chrf_norm"])

    print("\nTop 5 sentences where Fluency and chrF disagree most:")
    print("-" * 70)
    top = norm_df.nlargest(5, "flu_chrf_gap")
    for _, row in top.iterrows():
        print(f"  Sent {int(row['sentence_id']):2d} | {row['model']:12s} | "
              f"Fluency={row['fluency']:.2f} | chrF={row['chrf']:.1f} | "
              f"Gap={row['flu_chrf_gap']:.3f}")


# ─── Main ───
if __name__ == "__main__":
    merged_df, model_avg = load_data()
    if merged_df is None:
        exit(1)

    sys_corr = system_level_correlations(model_avg)
    sum_corr = summary_level_correlations(merged_df)
    model_ranking_comparison(model_avg)
    discrepancy_analysis(merged_df)

    pd.DataFrame(sys_corr).to_csv(os.path.join(OUTPUT_DIR, "system_level_correlations.csv"))
    pd.DataFrame(sum_corr).to_csv(os.path.join(OUTPUT_DIR, "summary_level_correlations.csv"))

    plot_heatmaps(sys_corr, sum_corr)
    plot_scatter_grid(merged_df)

    print("\n" + "=" * 70)
    print("ANALYSIS COMPLETE — All results saved to outputs/")
    print("=" * 70)
