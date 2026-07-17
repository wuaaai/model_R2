#!/usr/bin/env python3
"""
RQ4 Multi-Scenario Analysis — Box Plots with Bootstrap Distributions.

Generates:
  1. Full bootstrap distributions (saved to JSON for reproducibility)
  2. Box plots for each scenario showing metric distributions across bootstrap
  3. Formatted TXT table with median [IQR]

Reuses cached predictions from run_rq4_with_ci.py to skip model inference.
"""

import sys, os, argparse, time, json
import numpy as np
from collections import Counter
from pathlib import Path
from tqdm import tqdm

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker

# Project path
BASE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE))
os.chdir(str(BASE))

from preprocess.data_load import preprocess_data
from Task import initialize_task
from my_baselines.expert_selectv2 import acute_codes, chronic_codes
from utils import set_current_dataset, set_random_seed, seq_dataloader

OUTPUT_DIR = Path(__file__).resolve().parent
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
RESULTS_DIR = OUTPUT_DIR / "results"
FIGURES_DIR = OUTPUT_DIR / "figures"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Fast vectorized metrics
# ============================================================
def fast_micro_f1(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(np.float64)
    y_t, y_p = y_true.ravel().astype(np.float64), y_pred.ravel()
    tp = np.sum(y_t * y_p)
    fp = np.sum((1 - y_t) * y_p)
    fn = np.sum(y_t * (1 - y_p))
    denom = 2 * tp + fp + fn
    return 2 * tp / denom if denom > 0 else 0.0

def fast_micro_jaccard(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob > threshold).astype(np.float64)
    y_t, y_p = y_true.ravel().astype(np.float64), y_pred.ravel()
    tp = np.sum(y_t * y_p)
    fp = np.sum((1 - y_t) * y_p)
    fn = np.sum(y_t * (1 - y_p))
    denom = tp + fp + fn
    return tp / denom if denom > 0 else 0.0

from pyhealth.metrics import binary_metrics_fn as _pyhealth

METRIC_FUNCS = {
    "f1": fast_micro_f1,
    "jaccard": fast_micro_jaccard,
    "roc_auc": lambda yt, yp: _pyhealth(yt.ravel(), yp.ravel(), metrics=["roc_auc"])["roc_auc"],
    "pr_auc": lambda yt, yp: _pyhealth(yt.ravel(), yp.ravel(), metrics=["pr_auc"])["pr_auc"],
}

METRIC_LABELS = {"f1": "F1 Score", "jaccard": "Jaccard", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}

# ============================================================
# Bootstrap with full distribution saving
# ============================================================
def bootstrap_distribution(y_true_group, y_prob_group, metric_name,
                           n_bootstrap=2000, seed=42):
    """Run bootstrap and return full distribution of metric values."""
    metric_fn = METRIC_FUNCS[metric_name]
    rng = np.random.RandomState(seed)
    n = y_true_group.shape[0]
    point_est = metric_fn(y_true_group, y_prob_group)
    vals = np.zeros(n_bootstrap)

    for b in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        try:
            vals[b] = metric_fn(y_true_group[idx], y_prob_group[idx])
        except (ValueError, ZeroDivisionError):
            vals[b] = np.nan

    valid = vals[~np.isnan(vals)]
    return {
        "metric": metric_name,
        "point_estimate": float(point_est),
        "bootstrap_values": valid.tolist(),
        "n_bootstrap": n_bootstrap,
        "n_samples": n,
        "mean": float(np.mean(valid)),
        "median": float(np.median(valid)),
        "ci_95": [float(np.percentile(valid, 2.5)), float(np.percentile(valid, 97.5))],
        "iqr": [float(np.percentile(valid, 25)), float(np.percentile(valid, 75))],
        "std": float(np.std(valid)),
    }


# ============================================================
# Patient stratification
# ============================================================
def get_unique_codes(patient_sample):
    codes = set()
    for visit in patient_sample.get("conditions", []):
        for code in visit:
            codes.add(str(code))
    return codes

def stratify_patients(raw_samples, drug_dataset):
    n = len(raw_samples)
    strat = {}

    # Comorbidity
    n_conds = [len(get_unique_codes(s)) for s in raw_samples]
    t = np.percentile(n_conds, [33, 66])
    como = np.full(n, "Medium", dtype=object)
    for i, c in enumerate(n_conds):
        if c <= t[0]: como[i] = "Low"
        elif c > t[1]: como[i] = "High"
    strat["Comorbidity"] = {g: np.where(como == g)[0] for g in ["Low","Medium","High"]}

    # Rare disease
    all_codes = []
    for s in drug_dataset:
        if "conditions" in s:
            for v in s["conditions"]:
                for c in v:
                    all_codes.append(str(c))
    counts = Counter(all_codes)
    sorted_c = counts.most_common()
    rare = set(c for c, _ in sorted_c[int(len(sorted_c)*0.8):])
    has_rare = np.array([bool(get_unique_codes(s) & rare) for s in raw_samples])
    strat["Rare_Disease"] = {"Has_Rare": np.where(has_rare)[0],
                              "No_Rare": np.where(~has_rare)[0]}

    # Acute/Chronic
    ac_dom = np.zeros(n, dtype=bool)
    for i, s in enumerate(raw_samples):
        na, nc = 0, 0
        for v in s.get("conditions", []):
            for c in v:
                cs = str(c)
                if cs in acute_codes: na += 1
                if cs in chronic_codes: nc += 1
        ac_dom[i] = (na >= nc and (na + nc) > 0)
    strat["Acute_Chronic"] = {"Acute_Dominant": np.where(ac_dom)[0],
                               "Chronic_Dominant": np.where(~ac_dom)[0]}
    return strat


# ============================================================
# Box plot generation
# ============================================================
def generate_boxplots(all_distributions, n_bootstrap):
    """Generate one box plot figure per scenario with 4 metrics as subplots."""
    scenario_order = ["Comorbidity", "Rare_Disease", "Acute_Chronic"]
    group_colors = {
        "Low": "#4ECDC4", "Medium": "#FFE66D", "High": "#FF6B6B",
        "Has_Rare": "#FF6B6B", "No_Rare": "#4ECDC4",
        "Acute_Dominant": "#FF6B6B", "Chronic_Dominant": "#4ECDC4",
    }

    for sn in scenario_order:
        subgroups = all_distributions[sn]
        gnames = list(subgroups.keys())
        metrics = ["f1", "jaccard", "roc_auc", "pr_auc"]

        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle(f"RQ4: {sn.replace('_', ' ')} — Bootstrap Distributions "
                     f"(B={n_bootstrap:,})", fontsize=14, fontweight="bold")

        for ax, metric in zip(axes.flat, metrics):
            data_to_plot = []
            positions = []
            labels = []
            colors = []

            for gi, gn in enumerate(gnames):
                vals = subgroups[gn][metric]["bootstrap_values"]
                data_to_plot.append(vals)
                positions.append(gi + 1)
                labels.append(f"{gn}\n(n={subgroups[gn][metric]['n_samples']})")
                colors.append(group_colors.get(gn, "#888888"))

            bp = ax.boxplot(data_to_plot, positions=positions, widths=0.5,
                            patch_artist=True, showfliers=True, showmeans=True,
                            meanprops=dict(marker="D", markerfacecolor="red",
                                          markersize=6))

            for patch, color in zip(bp["boxes"], colors):
                patch.set_facecolor(color)
                patch.set_alpha(0.7)

            ax.set_xticks(positions)
            ax.set_xticklabels(labels, fontsize=10)
            ax.set_ylabel(METRIC_LABELS[metric], fontsize=11)
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.4f"))
            ax.grid(axis="y", alpha=0.3)

            # Add CI text
            y_min, y_max = ax.get_ylim()
            for gi, gn in enumerate(gnames):
                r = subgroups[gn][metric]
                ci_text = (f"μ={r['mean']:.4f}\n"
                          f"CI [{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}]")
                ax.text(gi + 1, y_max * 0.98, ci_text, ha="center", va="top",
                       fontsize=7, bbox=dict(boxstyle="round,pad=0.3",
                       facecolor="white", alpha=0.8))

        plt.tight_layout()
        fig_path = FIGURES_DIR / f"rq4_{sn.lower()}_boxplot.png"
        fig.savefig(str(fig_path), dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"  Box plot saved: {fig_path}")

    # Combined figure
    fig, axes = plt.subplots(3, 4, figsize=(22, 18))
    fig.suptitle(f"RQ4 Multi-Scenario Robustness Analysis — Bootstrap Distributions "
                 f"(B={n_bootstrap:,})", fontsize=15, fontweight="bold")

    for si, sn in enumerate(scenario_order):
        subgroups = all_distributions[sn]
        gnames = list(subgroups.keys())
        for mi, metric in enumerate(metrics):
            ax = axes[si, mi]
            data_to_plot = []
            positions = []
            for gi, gn in enumerate(gnames):
                vals = subgroups[gn][metric]["bootstrap_values"]
                data_to_plot.append(vals)
                positions.append(gi + 1)

            bp = ax.boxplot(data_to_plot, positions=positions, widths=0.5,
                            patch_artist=True, showfliers=True, showmeans=True,
                            meanprops=dict(marker="D", markerfacecolor="red", markersize=5))

            for patch, gn in zip(bp["boxes"], gnames):
                patch.set_facecolor(group_colors.get(gn, "#888888"))
                patch.set_alpha(0.7)

            ax.set_xticks(positions)
            ax.set_xticklabels(gnames, fontsize=8)
            if si == 0:
                ax.set_title(METRIC_LABELS[metric], fontsize=11, fontweight="bold")
            if mi == 0:
                ax.set_ylabel(sn.replace("_", "\n"), fontsize=9, fontweight="bold")
            ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
            ax.grid(axis="y", alpha=0.3)

    plt.tight_layout()
    combined_path = FIGURES_DIR / "rq4_all_scenarios_boxplot.png"
    fig.savefig(str(combined_path), dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Combined box plot saved: {combined_path}")


# ============================================================
# Main
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    set_current_dataset("mimic3")
    set_random_seed(222)

    print("=" * 70)
    print("RQ4 Box Plot Generation with Bootstrap Distributions")
    print(f"Bootstrap samples: {args.n_bootstrap}")
    print("=" * 70)

    # Load cached predictions
    y_pred = np.load(str(PREDICTIONS_DIR / "rq4_y_pred.npy"))
    y_true = np.load(str(PREDICTIONS_DIR / "rq4_y_true.npy"))
    print(f"\nLoaded predictions: y_pred={y_pred.shape}, y_true={y_true.shape}")

    # Collect raw samples for stratification
    print("\nCollecting raw patient samples for stratification...")
    drug_dataset = preprocess_data(
        argparse.Namespace(task="drug_rec_ts", dataset="mimic3",
                           developer=False, batch_size=16),
        task="drug_rec_ts"
    )
    _, _, _, _ = initialize_task(drug_dataset, argparse.Namespace(task="drug_rec"))
    _, _, test_loader = seq_dataloader(drug_dataset, batch_size=16)

    all_raw_samples = []
    for data in test_loader:
        if isinstance(data, dict):
            batch_data = data
        else:
            batch_data = data[0]
        bs = len(batch_data["visit_id"])
        for i in range(bs):
            all_raw_samples.append({"conditions": batch_data["conditions"][i]})
    all_raw_samples = all_raw_samples[:y_true.shape[0]]
    print(f"  Collected {len(all_raw_samples)} samples")

    # Stratify
    stratification = stratify_patients(all_raw_samples, drug_dataset)

    # Run bootstrap saving full distributions
    metrics = ["f1", "jaccard", "roc_auc", "pr_auc"]
    all_distributions = {}

    for sn in ["Comorbidity", "Rare_Disease", "Acute_Chronic"]:
        print(f"\n--- {sn} ---")
        all_distributions[sn] = {}
        for gn, indices in stratification[sn].items():
            if len(indices) == 0:
                continue
            yt_sub = y_true[indices]
            yp_sub = y_pred[indices]
            all_distributions[sn][gn] = {}
            print(f"  {gn} (n={len(indices)}):")
            for metric in metrics:
                t0 = time.time()
                r = bootstrap_distribution(yt_sub, yp_sub, metric,
                                          n_bootstrap=args.n_bootstrap)
                all_distributions[sn][gn][metric] = r
                print(f"    {metric}: median={r['median']:.4f}, "
                      f"IQR=[{r['iqr'][0]:.4f},{r['iqr'][1]:.4f}], "
                      f"CI=[{r['ci_95'][0]:.4f},{r['ci_95'][1]:.4f}] "
                      f"({time.time()-t0:.1f}s)")

    # Save full distributions
    json_path = RESULTS_DIR / "rq4_bootstrap_distributions.json"
    with open(json_path, "w") as f:
        json.dump(all_distributions, f, indent=2)
    print(f"\nDistributions saved: {json_path}")

    # Generate box plots
    print("\nGenerating box plots...")
    generate_boxplots(all_distributions, args.n_bootstrap)

    # Generate summary TXT with median + IQR
    lines = []
    lines.append("=" * 90)
    lines.append("RQ4 Multi-Scenario Analysis — Box Plot Data (Median [IQR])")
    lines.append(f"B={args.n_bootstrap:,} bootstrap samples | MIMIC-III")
    lines.append("=" * 90)

    for sn in ["Comorbidity", "Rare_Disease", "Acute_Chronic"]:
        lines.append(f"\n{'='*40} {sn} {'='*40}")
        subgroups = all_distributions[sn]
        gnames = list(subgroups.keys())
        for metric in metrics:
            lines.append(f"\n  {METRIC_LABELS[metric]}:")
            for gn in gnames:
                r = subgroups[gn][metric]
                lines.append(
                    f"    {gn:<20s}  median={r['median']:.4f}  "
                    f"IQR=[{r['iqr'][0]:.4f}, {r['iqr'][1]:.4f}]  "
                    f"95%CI=[{r['ci_95'][0]:.4f}, {r['ci_95'][1]:.4f}]  "
                    f"n={r['n_samples']}"
                )

    txt_path = RESULTS_DIR / "rq4_boxplot_data.txt"
    with open(txt_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nSummary saved: {txt_path}")
    print("\n".join(lines))
    print("\nDone!")


if __name__ == "__main__":
    main()
