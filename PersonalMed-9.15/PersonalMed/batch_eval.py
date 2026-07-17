"""
批量评估所有实验: 解析现有指标 + 跑 DDI 率。
结果输出到 logs/evaluation_summary/ 文件夹。

用法 (在服务器上):
    python batch_eval.py
"""

import os
import re
import sys
import glob
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from collections import defaultdict
import csv
import re

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dill
from preprocess.data_load import preprocess_data
from Task import initialize_task
from utils import set_random_seed, seq_dataloader, set_current_dataset
from my_baselines.my_baselines import Multi_DT


# ========================
# 1. 解析现有 final_result 文件
# ========================

def parse_result_file(filepath):
    """解析 final_result_*.txt，返回 {metric_name: (mean, std)}"""
    metrics = {}
    if not os.path.exists(filepath):
        return metrics
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            # 匹配: "F1:	0.6654 ± 0.0026 &" 或 "Jaccard:	0.4986 ± 0.0029 &"
            m = re.match(r'(.+?):\s+(\d+\.\d+)\s*[±$\\pm$\s]*(\d+\.\d+)?', line.strip())
            if m:
                name = m.group(1).strip()
                mean = float(m.group(2))
                std = float(m.group(3)) if m.group(3) else 0.0
                metrics[name] = (mean, std)
    return metrics


def classify_experiment(dirname):
    """从文件夹名判断实验类型"""
    info = {
        'model': 'Multi_DT',
        'task': 'unknown',
        'dataset': 'unknown',
        'batch_size': '?',
        'full_name': dirname
    }

    # 数据集
    if 'mimic3' in dirname:
        info['dataset'] = 'mimic3'
    elif 'mimic4' in dirname:
        info['dataset'] = 'mimic4'

    # 任务类型
    if '单任务疾病预测' in dirname or 'diag_pred' in dirname and 'multi_task' not in dirname:
        info['task'] = 'diag_pred'
    elif '单任务药物推荐' in dirname or 'drug_rec' in dirname and 'multi_task' not in dirname:
        info['task'] = 'drug_rec'
    elif 'multi_task' in dirname:
        info['task'] = 'multi_task'

    # 变体标记
    if 'MOE消融' in dirname:
        info['variant'] = 'no_moe'
    elif '专家选择器消融' in dirname:
        info['variant'] = 'no_expert_selector'
    elif '去掉正交损失' in dirname:
        info['variant'] = 'no_orth_loss'
    elif '正交损失0' in dirname or '正交损失0.001' in dirname or '正交损失0.1' in dirname or '正交损失1.0' in dirname:
        info['variant'] = 'orth_loss_weight'

    return info


# ========================
# 2. 批量 DDI 评估
# ========================

def build_ddi_for_dataset(dataset, your_atcs):
    """为指定数据集构建 DDI 矩阵"""
    from eval_ddi import get_ddi_matrix
    return get_ddi_matrix(your_atcs, dataset)


def batch_ddi_eval(experiment_dirs, output_dir):
    """
    对所有药物相关实验跑 DDI 评估 (mimic3 + mimic4)。
    每个数据集数据只加载一次，逐个 checkpoint 推理。
    """
    print("\n" + "=" * 60)
    print("  批量 DDI 评估 (mimic3 + mimic4)")
    print("=" * 60)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    combined_ddi_results = {}

    # 按数据集分组实验
    for dataset in ['mimic3', 'mimic4']:
        args_ns = argparse.Namespace(
            dataset=dataset, batch_size=16, dim=128, dropout=0.6,
            device_id=0, seed=222, threshold=0.5, developer=False
        )
        default_dim = 128
        set_current_dataset(dataset)
        set_random_seed(args_ns.seed)

        # 筛选当前数据集的实验
        ddi_experiments = []
        for d in experiment_dirs:
            info = classify_experiment(os.path.basename(d))
            if info['dataset'] == dataset and info['task'] in ('drug_rec', 'multi_task'):
                ckpt_path = os.path.join(d, 'best_model.ckpt')
                if os.path.exists(ckpt_path):
                    ddi_experiments.append((d, ckpt_path))

        if not ddi_experiments:
            continue

        print(f"\n[DDI Batch] {dataset}: {len(ddi_experiments)} 个实验")

        # 加载数据 (一次)
        print(f"[DDI Batch] 加载 {dataset} 数据...")
        drug_dataset = preprocess_data(args_ns, task="drug_rec_ts")
        Tokenizers_visit, Tokenizers_monitor, label_tokenizer, label_size = \
            initialize_task(drug_dataset, argparse.Namespace(task="drug_rec"))
        diag_dataset = preprocess_data(args_ns, task="diag_pred_ts")
        Tokenizers_visit2, Tokenizers_monitor2, label_tokenizer2, label_size2 = \
            initialize_task(diag_dataset, argparse.Namespace(task="diag_pred"))

        your_atcs = sorted(drug_dataset.get_all_tokens('drugs'))
        atc_to_idx = {a: i for i, a in enumerate(your_atcs)}

        # 构建 DDI 矩阵 (一次)
        print(f"[DDI Batch] 构建 {dataset} DDI 矩阵...")
        ddi_matrix = build_ddi_for_dataset(dataset, your_atcs)
        print(f"[DDI Batch] DDI 矩阵: {len(your_atcs)}×{len(your_atcs)}, {ddi_matrix.sum()//2} DDI pairs")

        # 获取测试集
        _, _, test_loader = seq_dataloader(drug_dataset, batch_size=args_ns.batch_size)
        idx2token = {v: k for k, v in label_tokenizer.vocabulary.token2idx.items()}

        all_ddi_results = {}
        for exp_dir, ckpt_path in tqdm(ddi_experiments, desc=f"DDI {dataset}"):
            try:
                info = classify_experiment(os.path.basename(exp_dir))
                use_moe = 'MOE消融' not in os.path.basename(exp_dir)

                # 从文件夹名检测 dim 参数
                dim_match = re.search(r'_dim(\d+)_', os.path.basename(exp_dir))
                exp_dim = int(dim_match.group(1)) if dim_match else default_dim

                model = Multi_DT(
                    Tokenizers_visit_event=(Tokenizers_visit, Tokenizers_visit2),
                    Tokenizers_monitor_event=(Tokenizers_monitor, Tokenizers_monitor2),
                    output_size=(label_size, label_size2),
                    device=device,
                    embedding_dim=exp_dim,
                    dropout=args_ns.dropout,
                    task="multi_task",
                    use_moe=use_moe
                )
                state_dict = torch.load(ckpt_path, map_location=device)
                model.load_state_dict(state_dict, strict=False)
                model.to(device)
                model.eval()

                all_ddi_rates = []
                all_pred_counts = []
                with torch.no_grad():
                    for data in test_loader:
                        if isinstance(data, dict):
                            batch_data = data
                        else:
                            batch_data = data[0]
                        output, _ = model(batch_data, task="drug")
                        y_prob = torch.sigmoid(output).cpu().numpy()

                        for i in range(len(batch_data['visit_id'])):
                            pred = (y_prob[i] > args_ns.threshold).astype(int)
                            pred_idx = np.where(pred == 1)[0].tolist()
                            drug_atcs = [idx2token.get(idx, '') for idx in pred_idx]
                            drug_atcs = [a for a in drug_atcs if a and a != '<pad>' and a in atc_to_idx]
                            vocab_indices = [atc_to_idx[a] for a in drug_atcs]

                            n_drugs = len(vocab_indices)
                            if n_drugs >= 2:
                                tp = n_drugs * (n_drugs - 1) / 2
                                dd = sum(1 for x in range(n_drugs) for y in range(x+1, n_drugs)
                                        if ddi_matrix[vocab_indices[x], vocab_indices[y]])
                                all_ddi_rates.append(dd / tp)
                            else:
                                all_ddi_rates.append(0.0)
                            all_pred_counts.append(n_drugs)

                ddi_mean = np.mean(all_ddi_rates) if all_ddi_rates else 0
                all_ddi_results[exp_dir] = {
                    'ddi_rate': ddi_mean,
                    'avg_pred_drugs': np.mean(all_pred_counts),
                    'num_samples': len(all_ddi_rates)
                }
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"  [WARN] {os.path.basename(exp_dir)}: {e}")
                all_ddi_results[exp_dir] = {'ddi_rate': None, 'error': str(e)}
        combined_ddi_results.update(all_ddi_results)

    return combined_ddi_results


# ========================
# 3. 主函数
# ========================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip_ddi', action='store_true', help='跳过 DDI 评估，只整理已有指标')
    parser.add_argument('--logs_dir', type=str, default='logs')
    parser.add_argument('--output_dir', type=str, default='logs/evaluation_summary')
    args = parser.parse_args()

    log_root = args.logs_dir
    output_dir = args.output_dir
    os.makedirs(output_dir, exist_ok=True)

    # 获取所有实验目录
    experiment_dirs = sorted(glob.glob(os.path.join(log_root, '*/')))
    experiment_dirs = [d.rstrip('/\\') for d in experiment_dirs if os.path.isdir(d)]
    print(f"找到 {len(experiment_dirs)} 个实验目录")

    # ===== Step 1: 解析已有指标 =====
    print("\n[Step 1] 解析已有 final_result 文件...")
    all_results = []
    for exp_dir in tqdm(experiment_dirs):
        info = classify_experiment(os.path.basename(exp_dir))
        row = {'experiment': os.path.basename(exp_dir), **info}

        # 解析 best loss 模型结果
        if info['task'] == 'multi_task':
            drug_file = os.path.join(exp_dir, 'final_result_drug_rec.txt')
            diag_file = os.path.join(exp_dir, 'final_result_diag_pred.txt')
            drug_jac_file = os.path.join(exp_dir, 'final_result_jaccard_drug_rec.txt')
            diag_jac_file = os.path.join(exp_dir, 'final_result_jaccard_diag_pred.txt')

            drug_m = parse_result_file(drug_file)
            diag_m = parse_result_file(diag_file)
            drug_j = parse_result_file(drug_jac_file)
            diag_j = parse_result_file(diag_jac_file)

            for k, v in drug_m.items():
                row[f'drug_{k}_mean'] = v[0]
                row[f'drug_{k}_std'] = v[1]
            for k, v in diag_m.items():
                row[f'diag_{k}_mean'] = v[0]
                row[f'diag_{k}_std'] = v[1]
            for k, v in drug_j.items():
                row[f'drug_jaccard_{k}_mean'] = v[0]
            for k, v in diag_j.items():
                row[f'diag_jaccard_{k}_mean'] = v[0]
        else:
            result_file = os.path.join(exp_dir, 'final_result.txt')
            jaccard_file = os.path.join(exp_dir, 'final_result_jaccard.txt')
            metrics = parse_result_file(result_file)
            jac_metrics = parse_result_file(jaccard_file)
            for k, v in metrics.items():
                row[f'{k}_mean'] = v[0]
                row[f'{k}_std'] = v[1]
            for k, v in jac_metrics.items():
                row[f'jaccard_{k}_mean'] = v[0]

        all_results.append(row)

    # ===== Step 2: DDI 评估 =====
    ddi_results = {}
    if not args.skip_ddi:
        ddi_results = batch_ddi_eval(experiment_dirs, output_dir)
        # 合并 DDI 结果
        for row in all_results:
            exp_dir = os.path.join(log_root, row['experiment'])
            if exp_dir in ddi_results:
                row['DDI_Rate'] = ddi_results[exp_dir].get('ddi_rate')
                row['Avg_Pred_Drugs'] = ddi_results[exp_dir].get('avg_pred_drugs')

    # ===== Step 3: 保存结果 =====
    # 3a. 全部实验汇总 CSV
    csv_path = os.path.join(output_dir, 'all_experiments_summary.csv')
    if all_results:
        # 收集所有可能的列名
        all_keys = set()
        for r in all_results:
            all_keys.update(r.keys())
        # 固定顺序: 基本信息在前
        fixed_keys = ['experiment', 'model', 'task', 'dataset', 'batch_size', 'variant',
                      'DDI_Rate', 'Avg_Pred_Drugs',
                      'drug_F1_mean', 'drug_Jaccard_mean', 'drug_ROC-AUC_mean', 'drug_PR-AUC_mean',
                      'diag_F1_mean', 'diag_Jaccard_mean', 'diag_ROC-AUC_mean', 'diag_PR-AUC_mean']
        remaining_keys = sorted(all_keys - set(fixed_keys))
        fieldnames = [k for k in fixed_keys if k in all_keys] + remaining_keys

        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\n[Summary] 全部实验汇总: {csv_path}")

    # 3b. 消融实验对比表 (按类别)
    ablation_groups = {
        'MoE消融 (mimic3)': [
            'Multi_DT_multi_task_mimic3_16 _2025-11-10_00-41-05_batch_size16_lr5e-4_dim128_dropout0.6_gamma0.2_step37_datasetmimic3',
            'Multi_DT_multi_task_mimic3_16 _not monitor_MOE消融_11.11_epoch_50_',
        ],
        '专家选择器消融 (mimic3)': [
            'Multi_DT_multi_task_mimic3_16 _2025-11-10_00-41-05_batch_size16_lr5e-4_dim128_dropout0.6_gamma0.2_step37_datasetmimic3',
            'Multi_DT_multi_task_mimic3_16 _not monitor_专家选择器消融_11.11_epoch_50_',
        ],
        '正交损失权重 (mimic3)': [
            'Multi_DT_multi_task_mimic3_16 _not monitor_正交损失0_epoch_50_',
            'Multi_DT_multi_task_mimic3_16 _not monitor_正交损失0.001_epoch_50_',
            'Multi_DT_multi_task_mimic3_16 _not monitor_正交损失0.1_epoch_50_',
            'Multi_DT_multi_task_mimic3_16 _not monitor_正交损失1.0_epoch_50_',
            'Multi_DT_multi_task_mimic3_16 _2025-11-10_00-41-05_batch_size16_lr5e-4_dim128_dropout0.6_gamma0.2_step37_datasetmimic3',
        ],
    }

    ablation_path = os.path.join(output_dir, 'ablation_comparison.txt')
    with open(ablation_path, 'w', encoding='utf-8') as f:
        f.write("消融实验对比报告\n")
        f.write("=" * 80 + "\n\n")
        for group_name, exp_names in ablation_groups.items():
            f.write(f"## {group_name}\n")
            f.write(f"{'Experiment':<60} {'DDI':>8} {'F1(drug)':>10} {'Jaccard(drug)':>12} {'F1(diag)':>10} {'Jaccard(diag)':>12}\n")
            f.write("-" * 112 + "\n")
            for exp_name in exp_names:
                row = next((r for r in all_results if r['experiment'] == exp_name), None)
                if row:
                    f.write(f"{exp_name[:58]:<60} "
                           f"{row.get('DDI_Rate', 'N/A') or 0:>8.4f} "
                           f"{row.get('drug_F1_mean', 0) or 0:>10.4f} "
                           f"{row.get('drug_Jaccard_mean', 0) or 0:>12.4f} "
                           f"{row.get('diag_F1_mean', 0) or 0:>10.4f} "
                           f"{row.get('diag_Jaccard_mean', 0) or 0:>12.4f}\n")
            f.write("\n")
    print(f"[Summary] 消融对比报告: {ablation_path}")

    print(f"\n所有结果已保存到: {output_dir}/")


if __name__ == '__main__':
    main()
