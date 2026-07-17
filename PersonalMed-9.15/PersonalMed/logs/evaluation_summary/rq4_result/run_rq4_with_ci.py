#!/usr/bin/env python3
"""
RQ4 Multi-Scenario Robustness Analysis with Bootstrap Confidence Intervals.

Addresses reviewer comment: "多场景分析中未标注误差棒或置信区间"

Scenarios:
  1. Comorbidity: Low / Medium / High (by unique diagnosis code count)
  2. Rare Disease: Has_Rare / No_Rare (tail 20% codes)
  3. Acute/Chronic: Acute_Dominant / Chronic_Dominant

Methodology:
  - For each scenario subgroup, run patient-level bootstrap (B=2,000)
  - Report mean ± 95% CI for F1, Jaccard, ROC-AUC, PR-AUC
  - Generate formatted text tables + LaTeX tables
"""

import sys, os, argparse, time, json, warnings
import numpy as np
import torch
import torch.nn.functional as F
from collections import Counter
from tqdm import tqdm
from pathlib import Path

warnings.filterwarnings("ignore")

# Project path
BASE = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE))
os.chdir(str(BASE))

from preprocess.data_load import preprocess_data
from Task import initialize_task
from my_baselines.my_baselines import Multi_DT
from my_baselines.expert_selectv2 import acute_codes, chronic_codes
from utils import set_current_dataset, set_random_seed, seq_dataloader

OUTPUT_DIR = Path(__file__).resolve().parent
PREDICTIONS_DIR = OUTPUT_DIR / "predictions"
RESULTS_DIR = OUTPUT_DIR / "results"
PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# Fast vectorized metrics (copied from statistical_tests)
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

# For ROC-AUC/PR-AUC we use pyhealth (slower but correct)
try:
    from pyhealth.metrics import binary_metrics_fn as _pyhealth_metrics_fn
    def slow_metric(y_true, y_prob, metric_name):
        return _pyhealth_metrics_fn(y_true.ravel(), y_prob.ravel(), metrics=[metric_name])[metric_name]
except ImportError:
    def slow_metric(y_true, y_prob, metric_name):
        return np.nan

METRIC_FUNCS = {
    "f1": fast_micro_f1,
    "jaccard": fast_micro_jaccard,
    "roc_auc": lambda yt, yp: slow_metric(yt, yp, "roc_auc"),
    "pr_auc": lambda yt, yp: slow_metric(yt, yp, "pr_auc"),
}


# ============================================================
# Bootstrap CI computation
# ============================================================
def bootstrap_ci_for_group(y_true_group, y_prob_group, metric_name,
                           n_bootstrap=2000, seed=42):
    """Compute bootstrap 95% CI for a metric on a specific subgroup."""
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
    ci_low = np.percentile(valid, 2.5)
    ci_high = np.percentile(valid, 97.5)
    std = np.std(valid)

    return {
        "mean": float(point_est),
        "ci_lower": float(ci_low),
        "ci_upper": float(ci_high),
        "std": float(std),
        "n_samples": n,
    }


# ============================================================
# Patient Stratification
# ============================================================
def get_unique_codes_for_patient(patient_sample):
    unique_codes = set()
    for visit in patient_sample['conditions']:
        for code in visit:
            unique_codes.add(str(code))
    return unique_codes


def stratify_patients(raw_samples, drug_dataset):
    """Assign each patient to scenario subgroups."""

    n_patients = len(raw_samples)
    stratification = {}

    # --- Scenario 1: Comorbidity (unique diagnosis count) ---
    num_conditions = []
    for s in raw_samples:
        unique_codes = get_unique_codes_for_patient(s)
        num_conditions.append(len(unique_codes))

    thresholds = np.percentile(num_conditions, [33, 66])
    t1, t2 = thresholds[0], thresholds[1]

    como_groups = np.full(n_patients, "Medium", dtype=object)
    for i, count in enumerate(num_conditions):
        if count <= t1:
            como_groups[i] = "Low"
        elif count > t2:
            como_groups[i] = "High"

    stratification["Comorbidity"] = {
        "Low": np.where(como_groups == "Low")[0],
        "Medium": np.where(como_groups == "Medium")[0],
        "High": np.where(como_groups == "High")[0],
    }

    # --- Scenario 2: Rare Disease ---
    all_codes = []
    for s in drug_dataset:
        if 'conditions' in s:
            for visit in s['conditions']:
                for code in visit:
                    all_codes.append(str(code))
    counts = Counter(all_codes)
    sorted_codes = counts.most_common()
    num_types = len(sorted_codes)
    rare_threshold_idx = int(num_types * 0.8)
    rare_codes = set([c for c, _ in sorted_codes[rare_threshold_idx:]])

    has_rare = np.zeros(n_patients, dtype=bool)
    for i, s in enumerate(raw_samples):
        unique_patient_codes = get_unique_codes_for_patient(s)
        for code in unique_patient_codes:
            if code in rare_codes:
                has_rare[i] = True
                break

    stratification["Rare_Disease"] = {
        "Has_Rare": np.where(has_rare)[0],
        "No_Rare": np.where(~has_rare)[0],
    }

    # --- Scenario 3: Acute/Chronic ---
    acute_dominant = np.zeros(n_patients, dtype=bool)
    for i, s in enumerate(raw_samples):
        n_acute, n_chronic = 0, 0
        for visit in s['conditions']:
            for code in visit:
                c_str = str(code)
                if c_str in acute_codes:
                    n_acute += 1
                if c_str in chronic_codes:
                    n_chronic += 1
        acute_dominant[i] = (n_acute >= n_chronic and (n_acute + n_chronic) > 0)

    stratification["Acute_Chronic"] = {
        "Acute_Dominant": np.where(acute_dominant)[0],
        "Chronic_Dominant": np.where(~acute_dominant)[0],
    }

    return stratification


# ============================================================
# Main Analysis
# ============================================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_bootstrap", type=int, default=2000)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--force_collect", action="store_true")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_current_dataset("mimic3")
    set_random_seed(222)

    # ---- Step 1: Load data and collect raw samples ----
    print("=" * 70)
    print("RQ4 Multi-Scenario Analysis with Bootstrap Confidence Intervals")
    print(f"Bootstrap samples: {args.n_bootstrap}")
    print("=" * 70)

    print("\n[1/5] Loading data...")
    drug_dataset = preprocess_data(
        argparse.Namespace(task="drug_rec_ts", dataset="mimic3",
                           developer=False, batch_size=16),
        task="drug_rec_ts"
    )
    Tokenizers_visit_drug, Tokenizers_monitor_drug, label_tokenizer_drug, label_size_drug = \
        initialize_task(drug_dataset, argparse.Namespace(task="drug_rec"))

    # For multi-task model, need diag tokenizers too
    diag_dataset = preprocess_data(
        argparse.Namespace(task="diag_pred_ts", dataset="mimic3",
                           developer=False, batch_size=16),
        task="diag_pred_ts"
    )
    Tokenizers_visit_diag, Tokenizers_monitor_diag, _, label_size_diag = \
        initialize_task(diag_dataset, argparse.Namespace(task="diag_pred"))

    _, _, test_loader = seq_dataloader(drug_dataset, batch_size=16)

    # ---- Step 2: Build model and load checkpoint ----
    print("\n[2/5] Building model and loading checkpoint...")
    model = Multi_DT(
        Tokenizers_visit_event=(Tokenizers_visit_drug, Tokenizers_visit_diag),
        Tokenizers_monitor_event=(Tokenizers_monitor_drug, Tokenizers_monitor_diag),
        output_size=(label_size_drug, label_size_diag),
        device=device,
        embedding_dim=128,
        dropout=0.6,
        task="multi_task",
        use_moe=True,
    )

    ckpt_path = (
        "logs/Multi_DT_multi_task_mimic3_16 _2025-11-10_00-41-05_"
        "batch_size16_lr5e-4_dim128_dropout0.6_gamma0.2_step37_"
        "datasetmimic3/best_model.ckpt"
    )

    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        print(f"  Loaded: {ckpt_path}")
    else:
        print(f"  ERROR: Checkpoint not found: {ckpt_path}")
        sys.exit(1)

    model.to(device)
    model.eval()

    # ---- Step 3: Run inference ----
    pred_cache = PREDICTIONS_DIR / "rq4_y_pred.npy"
    true_cache = PREDICTIONS_DIR / "rq4_y_true.npy"
    samples_cache = PREDICTIONS_DIR / "rq4_raw_indices.npy"

    if (pred_cache.exists() and true_cache.exists() and
        samples_cache.exists() and not args.force_collect):
        print("\n[3/5] Loading cached predictions...")
        y_pred = np.load(str(pred_cache))
        y_true = np.load(str(true_cache))
    else:
        print("\n[3/5] Running inference on test set...")
        all_preds, all_labels = [], []
        with torch.no_grad():
            for data in tqdm(test_loader, desc="  Inference"):
                if isinstance(data, dict):
                    batch_data = data
                else:
                    batch_data = data[0]

                batch_size = len(batch_data['visit_id'])
                y_t = np.zeros((batch_size, label_tokenizer_drug.get_vocabulary_size()))
                for i, codes in enumerate(batch_data['drugs']):
                    indices = label_tokenizer_drug.convert_tokens_to_indices(codes)
                    y_t[i, indices] = 1
                all_labels.append(y_t)

                output, _ = model(batch_data, task="drug")
                y_p = torch.sigmoid(output).cpu().numpy()
                all_preds.append(y_p)

        y_pred = np.concatenate(all_preds, axis=0)
        y_true = np.concatenate(all_labels, axis=0)

        np.save(str(pred_cache), y_pred)
        np.save(str(true_cache), y_true)
        print(f"  Saved: y_pred={y_pred.shape}, y_true={y_true.shape}")

    # ---- Step 4: Collect raw samples and stratify ----
    print("\n[4/5] Collecting raw patient samples for stratification...")
    all_raw_samples = []
    for data in test_loader:
        if isinstance(data, dict):
            batch_data = data
        else:
            batch_data = data[0]
        batch_size = len(batch_data['visit_id'])
        for i in range(batch_size):
            all_raw_samples.append({'conditions': batch_data['conditions'][i]})

    # Must match test set exactly
    n_test = y_true.shape[0]
    all_raw_samples = all_raw_samples[:n_test]
    print(f"  Collected {len(all_raw_samples)} patient samples")

    stratification = stratify_patients(all_raw_samples, drug_dataset)

    # ---- Step 5: Bootstrap analysis per subgroup ----
    print(f"\n[5/5] Bootstrap analysis (n={args.n_bootstrap})...")

    metrics = ["f1", "jaccard", "roc_auc", "pr_auc"]
    all_results = {}

    for scenario_name in ["Comorbidity", "Rare_Disease", "Acute_Chronic"]:
        print(f"\n  --- {scenario_name} ---")
        all_results[scenario_name] = {}
        subgroups = stratification[scenario_name]

        for group_name, indices in subgroups.items():
            if len(indices) == 0:
                print(f"    {group_name}: EMPTY, skipping")
                continue

            y_true_sub = y_true[indices]
            y_prob_sub = y_pred[indices]
            n_sub = len(indices)

            all_results[scenario_name][group_name] = {}
            print(f"    {group_name} (n={n_sub}):")

            for metric in metrics:
                t0 = time.time()
                result = bootstrap_ci_for_group(
                    y_true_sub, y_prob_sub, metric,
                    n_bootstrap=args.n_bootstrap
                )
                all_results[scenario_name][group_name][metric] = result
                print(f"      {metric}: {result['mean']:.4f} "
                      f"[{result['ci_lower']:.4f}, {result['ci_upper']:.4f}] "
                      f"({time.time()-t0:.1f}s)")

    # ---- Save results ----
    # JSON
    json_path = RESULTS_DIR / "rq4_bootstrap_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nJSON saved: {json_path}")

    # ---- Generate TXT tables ----
    txt_path = RESULTS_DIR / "rq4_results_with_ci.txt"
    lines = []
    lines.append("=" * 90)
    lines.append("RQ4 多场景鲁棒性分析 — 带 Bootstrap 95% 置信区间")
    lines.append("Dataset: MIMIC-III | Model: Multi_DT + MoE | Bootstrap: {:,} samples".format(args.n_bootstrap))
    lines.append("=" * 90)

    scenario_names_cn = {
        "Comorbidity": "场景1: 共病程度 (Comorbidity)",
        "Rare_Disease": "场景2: 罕见病 (Rare Disease)",
        "Acute_Chronic": "场景3: 急/慢性 (Acute vs Chronic)",
    }

    for scenario_name in ["Comorbidity", "Rare_Disease", "Acute_Chronic"]:
        lines.append("")
        lines.append("-" * 90)
        lines.append(scenario_names_cn[scenario_name])
        lines.append("-" * 90)

        subgroups = all_results[scenario_name]
        group_names = list(subgroups.keys())

        # Header
        header = f"{'Metric':<12}"
        for g in group_names:
            header += f" | {g + ' (n=' + str(subgroups[g]['f1']['n_samples']) + ')':>28}"
        lines.append(header)
        lines.append("-" * len(header))

        for metric in ["f1", "jaccard", "roc_auc", "pr_auc"]:
            metric_disp = {"f1": "F1", "jaccard": "Jaccard",
                           "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}[metric]
            row = f"{metric_disp:<12}"
            for g in group_names:
                r = subgroups[g][metric]
                s = f"{r['mean']:.4f} [{r['ci_lower']:.4f}, {r['ci_upper']:.4f}]"
                row += f" | {s:>28}"
            lines.append(row)

    # ---- LaTeX tables ----
    latex_path = RESULTS_DIR / "rq4_statistical_tests.tex"
    latex = []
    latex.append(r"\begin{table}[htbp]")
    latex.append(r"\centering")
    latex.append(
        r"\caption{Multi-scenario robustness analysis with bootstrap 95\% CI "
        f"(B={args.n_bootstrap:,}) on MIMIC-III."
    )
    latex.append(r"\label{tab:rq4_robustness}")
    latex.append(r"\begin{tabular}{llcccc}")
    latex.append(r"\toprule")
    latex.append(r"Scenario & Group & F1 & Jaccard & ROC-AUC & PR-AUC \\")
    latex.append(r"\midrule")

    for scenario_name in ["Comorbidity", "Rare_Disease", "Acute_Chronic"]:
        scenario_label = {
            "Comorbidity": "Comorbidity",
            "Rare_Disease": "Rare Disease",
            "Acute_Chronic": "Acute/Chronic",
        }[scenario_name]
        subgroups = all_results[scenario_name]
        first = True
        for group_name in list(subgroups.keys()):
            r = subgroups[group_name]
            sname = scenario_label if first else ""
            first = False
            f1 = f"{r['f1']['mean']:.4f} [{r['f1']['ci_lower']:.4f},{r['f1']['ci_upper']:.4f}]"
            jac = f"{r['jaccard']['mean']:.4f} [{r['jaccard']['ci_lower']:.4f},{r['jaccard']['ci_upper']:.4f}]"
            roc = f"{r['roc_auc']['mean']:.4f} [{r['roc_auc']['ci_lower']:.4f},{r['roc_auc']['ci_upper']:.4f}]"
            pr = f"{r['pr_auc']['mean']:.4f} [{r['pr_auc']['ci_lower']:.4f},{r['pr_auc']['ci_upper']:.4f}]"
            latex.append(
                f"  {sname} & {group_name} & {f1} & {jac} & {roc} & {pr} \\\\"
            )
        latex.append(r"\midrule")

    latex.append(r"\bottomrule")
    latex.append(r"\end{tabular}")
    latex.append(r"\vspace{4pt}")
    latex.append(r"\footnotesize Values shown as mean [95\% bootstrap CI]. "
                 f"B={args.n_bootstrap:,} patient-level bootstrap resamples.")
    latex.append(r"\end{table}")

    with open(latex_path, "w") as f:
        f.write("\n".join(latex))

    # Write TXT
    with open(txt_path, "w") as f:
        f.write("\n".join(lines))
        f.write("\n\n")
        f.write("=" * 90 + "\n")
        f.write("LaTeX Table (for paper)\n")
        f.write("=" * 90 + "\n")
        f.write("\n".join(latex))

    print(f"\nTXT table saved: {txt_path}")
    print(f"LaTeX table saved: {latex_path}")

    # Print final summary
    print("\n" + "\n".join(lines))

    print("\nDone!")


if __name__ == "__main__":
    main()
