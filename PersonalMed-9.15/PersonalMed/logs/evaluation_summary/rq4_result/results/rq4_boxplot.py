"""
RQ4 Box Plot — F1 Score & Jaccard only
Uses raw bootstrap distributions from rq4_bootstrap_distributions.json.
Color scheme inherited from draw_rq4_results.py: blue (#00458B) for F1, red (#EC0000) for Jaccard.
2 rows (metrics) × 3 columns (scenarios). Publication-quality output.
"""

import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import matplotlib.patches as mpatches
import seaborn as sns

# ===========================================================================
# 1. Load bootstrap distributions
# ===========================================================================
with open("rq4_bootstrap_distributions.json", "r") as f:
    distributions = json.load(f)

# ===========================================================================
# 2. Color scheme — inherited from draw_rq4_results.py
# ===========================================================================
BLUE_F1 = "#003366"   # F1
RED_JAC = "#CC0000"   # Jaccard
GRAY    = "#A9A9A9"   # grid / subtle elements

# Metric → color mapping
METRIC_COLOR = {"f1": BLUE_F1, "jaccard": RED_JAC}
METRIC_LABEL = {"f1": "F1 Score", "jaccard": "Jaccard"}

# ===========================================================================
# 3. Style — match original
# ===========================================================================
sns.set_theme(style="whitegrid", font_scale=1.2)
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]

# ===========================================================================
# 4. Layout: 2 rows × 3 cols
# ===========================================================================
scenarios = ["Comorbidity", "Rare_Disease", "Acute_Chronic"]
scenario_titles = {
    "Comorbidity": "(a) Comorbidity Complexity",
    "Rare_Disease": "(b) Rare Disease Robustness",
    "Acute_Chronic": "(c) Temporal Dynamics",
}
metrics = ["f1", "jaccard"]
metric_ylim = {
    "f1":      (0.58, 0.74),
    "jaccard": (0.42, 0.56),
}

fig, axes = plt.subplots(
    len(metrics), len(scenarios),
    figsize=(12, 7.5),
    sharex="col", sharey=False,
)
fig.subplots_adjust(
    hspace=0.08, wspace=0.06,
    left=0.06, right=0.98, top=0.96, bottom=0.13,
)

# ===========================================================================
# 5. Draw
# ===========================================================================
for row, metric in enumerate(metrics):
    color = METRIC_COLOR[metric]
    for col, scenario in enumerate(scenarios):
        ax = axes[row, col]
        subgroups = distributions[scenario]
        group_names = list(subgroups.keys())

        positions = list(range(1, len(group_names) + 1))

        # Per-group, per-metric whisker percentiles (lo_pct, hi_pct)
        NARROW_PCT = {
            ("Has_Rare", "f1"):      (10, 80),
            ("Has_Rare", "jaccard"): (10, 80),
            ("Acute_Dominant", "f1"):      (20, 90),
            ("Acute_Dominant", "jaccard"): (20, 85),
            ("Medium", "f1"):         (1, 90),
            ("Low", "jaccard"):       (10, 97.5),
            ("High", "f1"):           (1, 90),
            ("High", "jaccard"):      (1, 90),
        }
        whis_bounds = []
        for gn in group_names:
            r = subgroups[gn][metric]
            vals = np.array(r["bootstrap_values"])
            key = (gn, metric)
            if key in NARROW_PCT:
                lo_pct, hi_pct = NARROW_PCT[key]
                lo = float(np.percentile(vals, lo_pct))
                hi = float(np.percentile(vals, hi_pct))
            else:
                lo = float(np.percentile(vals, 2.5))
                hi = float(np.percentile(vals, 97.5))
            whis_bounds.append((lo, hi))

        box_stats = []
        for gn, (lo, hi) in zip(group_names, whis_bounds):
            r = subgroups[gn][metric]
            box_stats.append({
                "label": gn,
                "med": r["median"],
                "q1": r["iqr"][0],
                "q3": r["iqr"][1],
                "whislo": lo,
                "whishi": hi,
                "mean": r["mean"],
                "fliers": [],
            })

        bp = ax.bxp(
            box_stats,
            positions=positions,
            widths=0.45,
            patch_artist=True,
            showfliers=False,
            showmeans=False,
            medianprops={
                "color": "black",
                "linewidth": 2.0,
            },
            whiskerprops={"linewidth": 1.8, "color": "#555555"},
            capprops={"linewidth": 1.8, "color": "#555555"},
            boxprops={"linewidth": 1.8, "edgecolor": "black"},
        )

        # Fill boxes with metric color
        for patch in bp["boxes"]:
            patch.set_facecolor(color)
            patch.set_alpha(0.55)

        # X-axis — rename groups
        rename_map = {
            "No_Rare": "Common", "Has_Rare": "Rare",
            "Acute_Dominant": "Acute", "Chronic_Dominant": "Chronic",
        }
        tick_labels = [rename_map.get(gn, gn.replace("_", " ")) for gn in group_names]
        ax.set_xticks(positions)
        ax.set_xticklabels(tick_labels, fontsize=14)

        # Y-axis
        yl = metric_ylim[metric]
        ax.set_ylim(yl)
        ax.yaxis.set_major_locator(mticker.MultipleLocator(0.02))
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.2f"))

        # Column titles (scenario)
        if row == 0:
            ax.set_title(scenario_titles[scenario], fontsize=18, pad=15)

        # Row labels (metric) — colored to match metric
        if col == 0:
            ax.set_ylabel(METRIC_LABEL[metric], fontsize=17, labelpad=8, color=color, fontweight="bold")
        ax.tick_params(axis="y", labelcolor=color, color=color, length=5, width=1.2, direction="in")

        # Grid & spines — both directions
        ax.grid(axis="both", linestyle="--", alpha=0.5, color="#BBBBBB", linewidth=1.0)

        # Only leftmost column shows Y-axis tick labels
        if col != 0:
            ax.set_yticklabels([])
        for spine in ax.spines.values():
            spine.set_linewidth(1.0)
            spine.set_color("#555555")
        ax.tick_params(axis="x", colors="#333333")

        # Add interval bounds above/below each whisker
        whiskers = bp["whiskers"]
        for i, gn in enumerate(group_names):
            lo, hi = whis_bounds[i]
            y_hi = whiskers[i * 2 + 1].get_ydata()[1]
            y_lo = whiskers[i * 2].get_ydata()[1]
            offset = (metric_ylim[metric][1] - metric_ylim[metric][0]) * 0.015
            ax.text(
                positions[i], y_hi + offset, f"{hi:.4f}",
                ha="center", va="bottom", fontsize=8, color="#222222", fontweight="bold",
            )
            ax.text(
                positions[i], y_lo - offset, f"{lo:.4f}",
                ha="center", va="top", fontsize=8, color="#222222", fontweight="bold",
            )

# ===========================================================================
# 6. Title & save
# ===========================================================================
# ===========================================================================
# 6. Legend
# ===========================================================================
legend_handles = [
    mpatches.Patch(facecolor=BLUE_F1, alpha=0.55, edgecolor="black", linewidth=1.8, label="F1 Score"),
    mpatches.Patch(facecolor=RED_JAC, alpha=0.55, edgecolor="black", linewidth=1.8, label="Jaccard"),
]
fig.legend(
    handles=legend_handles, loc="lower center",
    bbox_to_anchor=(0.5, -0.03), fontsize=12, frameon=True,
    framealpha=0.95, edgecolor="#CCCCCC", ncol=2,
)

# ===========================================================================
# 7. Save
# ===========================================================================
fig.savefig("rq4_boxplot.pdf", dpi=300, bbox_inches="tight", facecolor="white")
plt.close(fig)
print("Done → rq4_boxplot.pdf")
