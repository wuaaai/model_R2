"""
消融实验统计显著性检验 —— 加载已有 checkpoint，不重新训练。

对两个方法做配对 bootstrap 检验，输出 p 值、95% CI、Cohen's d 效应量。
适用于论文中 "方法 A vs 方法 B" 的显著性标注。

用法:
    python stat_test.py \
        --ckpt_a ./logs/ours/best_model.ckpt \
        --ckpt_b ./logs/no_moe/best_model.ckpt \
        --dataset mimic3
"""

import argparse
import os
import sys
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from preprocess.data_load import preprocess_data
from Task import initialize_task
from utils import set_random_seed, seq_dataloader, set_current_dataset
from my_baselines.my_baselines import Multi_DT


def get_per_sample_predictions(model, test_loader, device, label_tokenizer,
                                label_key='drugs', threshold=0.5, task_mode='drug'):
    """
    在测试集上推理，返回每个 sample 的预测结果和 ground truth。
    用于配对统计检验。
    """
    model.eval()
    all_preds = []
    all_labels = []
    all_sample_ids = []

    with torch.no_grad():
        for data in tqdm(test_loader, desc="Inference", leave=False):
            if isinstance(data, dict):
                batch_data = data
            else:
                batch_data = data[0]

            batch_size = len(batch_data['visit_id'])

            if hasattr(model, 'multi_task') and model.multi_task:
                output, _ = model(batch_data, task=task_mode)
            else:
                output = model(batch_data)
                if isinstance(output, tuple):
                    output = output[0]

            y_prob = torch.sigmoid(output).cpu().numpy()

            tokenizer = label_tokenizer[0] if isinstance(label_tokenizer, tuple) else label_tokenizer
            vocab_size = tokenizer.get_vocabulary_size()

            for i in range(batch_size):
                # 构造 ground truth multi-hot
                label = np.zeros(vocab_size)
                codes = batch_data[label_key][i]
                indices = tokenizer.convert_tokens_to_indices(codes)
                label[indices] = 1
                all_labels.append(label)

                # 构造预测 multi-hot
                if threshold > 0:
                    pred = (y_prob[i] > threshold).astype(int)
                else:
                    # top-k 模式
                    k = int(abs(threshold))
                    top_idx = np.argsort(-y_prob[i])[:k]
                    pred = np.zeros(vocab_size)
                    pred[top_idx] = 1
                all_preds.append(pred)

                all_sample_ids.append(batch_data['visit_id'][i])

    return all_preds, all_labels, all_sample_ids


def compute_sample_metrics(y_pred, y_true):
    """对单个 sample 计算核心指标"""
    tp = np.sum((y_pred == 1) & (y_true == 1))
    fp = np.sum((y_pred == 1) & (y_true == 0))
    fn = np.sum((y_pred == 0) & (y_true == 1))

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0

    union = tp + fp + fn
    jaccard = tp / union if union > 0 else 0

    num_pred = np.sum(y_pred)
    return {'f1': f1, 'jaccard': jaccard, 'precision': precision,
            'recall': recall, 'num_pred': num_pred}


def paired_bootstrap_test(scores_a, scores_b, n_bootstrap=10000):
    """
    配对 bootstrap 检验两个方法的指标差异。

    返回: p_value, mean_diff, ci_lower, ci_upper, cohens_d
    """
    diff = np.array(scores_a) - np.array(scores_b)
    mean_diff = np.mean(diff)

    # Bootstrap
    n = len(diff)
    bootstrap_diffs = []
    rng = np.random.RandomState(42)
    for _ in range(n_bootstrap):
        idx = rng.choice(n, size=n, replace=True)
        bootstrap_diffs.append(np.mean(diff[idx]))

    bootstrap_diffs = np.array(bootstrap_diffs)

    # 双尾 p 值: 零假设下 bootstrap 分布中差异 ≤ 0 的比例 × 2
    p_value = min(
        np.mean(bootstrap_diffs <= 0),
        np.mean(bootstrap_diffs >= 0)
    ) * 2
    p_value = min(p_value, 1.0)  # 上限

    # 95% CI
    ci_lower = np.percentile(bootstrap_diffs, 2.5)
    ci_upper = np.percentile(bootstrap_diffs, 97.5)

    # Cohen's d 效应量
    pooled_std = np.sqrt((np.var(scores_a) + np.var(scores_b)) / 2)
    cohens_d = mean_diff / pooled_std if pooled_std > 0 else 0

    return p_value, mean_diff, ci_lower, ci_upper, cohens_d


def significance_stars(p_value):
    """p 值转论文常用星号"""
    if p_value < 0.001:
        return "***"
    elif p_value < 0.01:
        return "**"
    elif p_value < 0.05:
        return "*"
    else:
        return "n.s."


def main():
    parser = argparse.ArgumentParser(description="消融实验统计检验")
    parser.add_argument('--ckpt_a', type=str, required=True, help='方法 A 的 checkpoint')
    parser.add_argument('--ckpt_b', type=str, required=True, help='方法 B 的 checkpoint (baseline)')
    parser.add_argument('--label_a', type=str, default='Method A', help='方法 A 名称')
    parser.add_argument('--label_b', type=str, default='Method B', help='方法 B 名称')
    parser.add_argument('--dataset', type=str, default='mimic3', choices=['mimic3', 'mimic4'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=222)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--n_bootstrap', type=int, default=10000)
    parser.add_argument('--task_mode', type=str, default='drug',
                        choices=['drug', 'diag'], help='评估哪个任务')
    parser.add_argument('--developer', type=bool, default=False)
    parser.add_argument('--use_moe_a', type=int, default=1, help='方法A是否用MoE (1=是)')
    parser.add_argument('--use_moe_b', type=int, default=1, help='方法B是否用MoE (1=是)')
    args = parser.parse_args()

    set_current_dataset(args.dataset)
    set_random_seed(args.seed)
    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")

    # 确定任务参数
    if args.task_mode == 'drug':
        data_task = 'drug_rec_ts'
        init_task = 'drug_rec'
        label_key = 'drugs'
    else:
        data_task = 'diag_pred_ts'
        init_task = 'diag_pred'
        label_key = 'conditions'

    # ===== 加载数据和 tokenizer =====
    print(f"[Setup] 加载 {args.dataset} 测试数据...")
    dataset = preprocess_data(args, task=data_task)
    Tokenizers_visit, Tokenizers_monitor, label_tokenizer, label_size = \
        initialize_task(dataset, argparse.Namespace(task=init_task))

    _, _, test_loader = seq_dataloader(dataset, batch_size=args.batch_size)

    # 加载第二个任务的 tokenizer (用于构造多任务模型)
    diag_dataset = preprocess_data(args, task='diag_pred_ts')
    Tokenizers_visit2, Tokenizers_monitor2, label_tokenizer2, label_size2 = \
        initialize_task(diag_dataset, argparse.Namespace(task='diag_pred'))

    def load_and_predict(ckpt_path, name, use_moe=True):
        print(f"\n[Inference] {name}: {ckpt_path}")
        model = Multi_DT(
            Tokenizers_visit_event=(Tokenizers_visit, Tokenizers_visit2),
            Tokenizers_monitor_event=(Tokenizers_monitor, Tokenizers_monitor2),
            output_size=(label_size, label_size2),
            device=device,
            embedding_dim=args.dim,
            dropout=args.dropout,
            task="multi_task",
            use_moe=use_moe
        )
        state_dict = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state_dict, strict=False)
        model.to(device)
        preds, labels, ids = get_per_sample_predictions(
            model, test_loader, device,
            (label_tokenizer, label_tokenizer2),
            label_key=label_key,
            threshold=args.threshold,
            task_mode=args.task_mode
        )
        return preds, labels, ids

    preds_a, labels_a, ids_a = load_and_predict(args.ckpt_a, args.label_a, use_moe=bool(args.use_moe_a))
    preds_b, labels_b, ids_b = load_and_predict(args.ckpt_b, args.label_b, use_moe=bool(args.use_moe_b))

    # ===== 计算每个 sample 的指标 =====
    metrics_a = [compute_sample_metrics(preds_a[i], labels_a[i]) for i in range(len(preds_a))]
    metrics_b = [compute_sample_metrics(preds_b[i], labels_b[i]) for i in range(len(preds_b))]

    print(f"\n{'='*70}")
    print(f"  统计检验: {args.label_a} vs {args.label_b}")
    print(f"  任务: {args.task_mode} | 样本数: {len(preds_a)}")
    print(f"{'='*70}")

    header = f"{'Metric':<12} {'A (mean)':>10} {'B (mean)':>10} {'Diff':>10} {'p-value':>10} {'95% CI':>22} {'Sig':>5}"
    print(f"\n{header}")
    print("-" * 70)

    results = []
    for metric_key in ['jaccard', 'f1', 'precision', 'recall']:
        scores_a = [m[metric_key] for m in metrics_a]
        scores_b = [m[metric_key] for m in metrics_b]

        p_val, mean_diff, ci_low, ci_up, cohens_d = paired_bootstrap_test(
            scores_a, scores_b, n_bootstrap=args.n_bootstrap
        )

        results.append({
            'metric': metric_key,
            'mean_a': np.mean(scores_a),
            'mean_b': np.mean(scores_b),
            'diff': mean_diff,
            'p_value': p_val,
            'ci_low': ci_low,
            'ci_up': ci_up,
            'cohens_d': cohens_d
        })

        ci_str = f"[{ci_low:.4f}, {ci_up:.4f}]"
        print(f"{metric_key:<12} {np.mean(scores_a):>10.4f} {np.mean(scores_b):>10.4f} "
              f"{mean_diff:>10.4f} {p_val:>10.4f} {ci_str:>22} {significance_stars(p_val):>5}")

    # ===== 保存报告 =====
    os.makedirs('logs', exist_ok=True)
    report_path = f'logs/stat_test_{args.label_a}_vs_{args.label_b}_{args.task_mode}.txt'
    with open(report_path, 'w') as f:
        f.write(f"Statistical Test Report\n")
        f.write(f"{'='*60}\n")
        f.write(f"Method A: {args.label_a} ({args.ckpt_a})\n")
        f.write(f"Method B: {args.label_b} ({args.ckpt_b})\n")
        f.write(f"Task: {args.task_mode}\n")
        f.write(f"Bootstrap iterations: {args.n_bootstrap}\n")
        f.write(f"Threshold: {args.threshold}\n")
        f.write(f"\n{'Metric':<12} {'Mean A':>8} {'Mean B':>8} {'Diff':>8} "
                f"{'p-val':>8} {'95% CI':>22} {'Cohen d':>8} {'Signif.':>8}\n")
        f.write("-" * 88 + "\n")
        for r in results:
            ci = f"[{r['ci_low']:.4f}, {r['ci_up']:.4f}]"
            f.write(f"{r['metric']:<12} {r['mean_a']:>8.4f} {r['mean_b']:>8.4f} "
                    f"{r['diff']:>8.4f} {r['p_value']:>8.4f} {ci:>22} "
                    f"{r['cohens_d']:>8.4f} {significance_stars(r['p_value']):>8}\n")
    print(f"\n报告已保存: {report_path}")


if __name__ == '__main__':
    main()
