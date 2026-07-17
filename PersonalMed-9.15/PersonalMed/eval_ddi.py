"""
DDI 评估脚本 —— 加载已有 checkpoint，直接出 DDI 率，不重新训练。

支持 mimic3 和 mimic4。mimic3 复用 CausalMed 预构建矩阵；mimic4 用 CausalMed 的
drug-atc.csv + drug-DDI.csv 从零构建。

用法:
    python eval_ddi.py --checkpoint <path_to_ckpt> --dataset mimic3
    python eval_ddi.py --checkpoint <path_to_ckpt> --dataset mimic4
"""

import argparse
import csv
import os
import sys
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import dill
from preprocess.data_load import preprocess_data
from Task import initialize_task
from utils import set_random_seed, seq_dataloader, set_current_dataset
from my_baselines.my_baselines import Multi_DT

CAUSALMED_ROOT = '../../CausalMed-main/CausalMed-main/data'
DDI_CSV = 'data/drug-DDI.csv'


def build_ddi_matrix_from_scratch(your_atcs, drug_atc_csv, ddi_csv):
    """
    从 drug-atc.csv + drug-DDI.csv 构建 ATC-3 × ATC-3 DDI 矩阵。
    对齐到 your_atcs 词汇表。
    """
    print(f"[DDI Build] 从 drug-atc.csv 构建 CID→ATC 映射...")

    # Step 1: CID → ATC-3 codes
    cid_to_atc3 = defaultdict(set)
    with open(drug_atc_csv, 'r') as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            cid = row[0].strip()
            for atc in row[1:]:
                atc = atc.strip()
                if len(atc) >= 4:
                    cid_to_atc3[cid].add(atc[:4])

    # 过滤只看你词汇表中有的 ATC-3 (加速)
    your_set = set(your_atcs)
    cid_to_atc3 = {cid: atcs & your_set for cid, atcs in cid_to_atc3.items()}
    cid_to_atc3 = {cid: atcs for cid, atcs in cid_to_atc3.items() if atcs}
    print(f"  映射到 {len(cid_to_atc3)} 个 CID → {sum(len(v) for v in cid_to_atc3.values())} 个 ATC-3 关联")

    # Step 2: 读 DDI pairs
    print(f"[DDI Build] 读取 DDI pairs...")
    ddi_pairs = set()
    with open(ddi_csv, 'r') as f:
        reader = csv.reader(f)
        next(reader)  # skip header
        for row in reader:
            if len(row) >= 2:
                ddi_pairs.add((row[0].strip(), row[1].strip()))

    # Step 3: 构建 ATC-3 × ATC-3 矩阵
    n = len(your_atcs)
    atc_to_idx = {a: i for i, a in enumerate(your_atcs)}
    ddi = np.zeros((n, n), dtype=np.int32)

    ddi_pair_count = 0
    for cid1, cid2 in tqdm(ddi_pairs, desc="  Building DDI matrix"):
        if cid1 not in cid_to_atc3 or cid2 not in cid_to_atc3:
            continue
        for atc_i in cid_to_atc3[cid1]:
            for atc_j in cid_to_atc3[cid2]:
                if atc_i == atc_j:
                    continue
                i, j = atc_to_idx[atc_i], atc_to_idx[atc_j]
                if ddi[i, j] == 0:
                    ddi[i, j] = ddi[j, i] = 1
                    ddi_pair_count += 1

    print(f"  DDI 矩阵: {n}×{n}, {ddi_pair_count} ATC-3 DDI pairs")
    return ddi


def build_ddi_matrix_from_cached(your_atcs, voc_path, ddi_path):
    """从 CausalMed 的 voc_final.pkl + ddi_A_final.pkl 构建 (mimic3 专用)"""
    voc = dill.load(open(voc_path, 'rb'))
    med_voc = voc['med_voc']
    cm_atcs = [med_voc.idx2word[i] for i in range(len(med_voc.idx2word))]
    cm_ddi = dill.load(open(ddi_path, 'rb'))
    cm_atc_to_idx = {a: i for i, a in enumerate(cm_atcs)}

    your_atcs = sorted(your_atcs)
    n = len(your_atcs)
    ddi = np.zeros((n, n), dtype=np.int32)

    for i, atc_i in enumerate(your_atcs):
        for j, atc_j in enumerate(your_atcs):
            if i >= j:
                continue
            if atc_i in cm_atc_to_idx and atc_j in cm_atc_to_idx:
                ci, cj = cm_atc_to_idx[atc_i], cm_atc_to_idx[atc_j]
                if cm_ddi[ci, cj] == 1 or cm_ddi[cj, ci] == 1:
                    ddi[i, j] = ddi[j, i] = 1

    ddi_pairs = ddi.sum() // 2
    print(f"[DDI Matrix] {n}×{n}, {ddi_pairs} ATC-3 DDI pairs")
    print(f"[DDI Matrix] CausalMed 覆盖: {len(set(your_atcs) & set(cm_atcs))}/{n} ATC-3")
    return ddi


def get_ddi_matrix(your_atcs, dataset):
    """根据数据集类型构建 DDI 矩阵"""
    if dataset == 'mimic3':
        voc_path = f'{CAUSALMED_ROOT}/mimic3/output/voc_final.pkl'
        ddi_path = f'{CAUSALMED_ROOT}/mimic3/output/ddi_A_final.pkl'
        if os.path.exists(voc_path) and os.path.exists(ddi_path):
            return build_ddi_matrix_from_cached(your_atcs, voc_path, ddi_path)

    # mimic4 或 fallback: 从 scratch 构建
    drug_atc_csv = f'{CAUSALMED_ROOT}/{dataset}/input/drug-atc.csv'
    if not os.path.exists(drug_atc_csv):
        raise FileNotFoundError(f"drug-atc.csv 不存在: {drug_atc_csv}")
    return build_ddi_matrix_from_scratch(your_atcs, drug_atc_csv, DDI_CSV)


def compute_ddi_rate(predicted_drug_indices, ddi_matrix):
    n = len(predicted_drug_indices)
    if n < 2:
        return 0.0
    total_pairs = n * (n - 1) / 2
    dd_pairs = sum(1 for i in range(n) for j in range(i + 1, n)
                   if ddi_matrix[predicted_drug_indices[i], predicted_drug_indices[j]])
    return dd_pairs / total_pairs


def main():
    parser = argparse.ArgumentParser(description="DDI 评估")
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--dataset', type=str, default='mimic3', choices=['mimic3', 'mimic4'])
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=222)
    parser.add_argument('--threshold', type=float, default=0.5)
    parser.add_argument('--top_k', type=int, default=None)
    parser.add_argument('--use_moe', type=int, default=1, help='1=with MoE, 0=without MoE')
    parser.add_argument('--developer', type=bool, default=False)
    args = parser.parse_args()

    set_current_dataset(args.dataset)
    set_random_seed(args.seed)
    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")

    # ===== 1. 加载数据 =====
    print(f"[Step 1] 加载 {args.dataset} 数据...")
    drug_dataset = preprocess_data(args, task="drug_rec_ts")
    Tokenizers_visit, Tokenizers_monitor, label_tokenizer, label_size = \
        initialize_task(drug_dataset, argparse.Namespace(task="drug_rec"))

    your_atcs = sorted(drug_dataset.get_all_tokens('drugs'))
    atc_to_idx = {a: i for i, a in enumerate(your_atcs)}
    print(f"  ATC-3 词汇: {len(your_atcs)} 个")

    # ===== 2. 构建 DDI 矩阵 =====
    print(f"[Step 2] 构建 {args.dataset} DDI 矩阵...")
    ddi_matrix = get_ddi_matrix(your_atcs, args.dataset)

    # ===== 3. 加载模型 =====
    print(f"[Step 3] 加载模型: {args.checkpoint}")
    diag_dataset = preprocess_data(args, task="diag_pred_ts")
    Tokenizers_visit_diag, Tokenizers_monitor_diag, label_tokenizer_diag, label_size_diag = \
        initialize_task(diag_dataset, argparse.Namespace(task="diag_pred"))

    model = Multi_DT(
        Tokenizers_visit_event=(Tokenizers_visit, Tokenizers_visit_diag),
        Tokenizers_monitor_event=(Tokenizers_monitor, Tokenizers_monitor_diag),
        output_size=(label_size, label_size_diag),
        device=device,
        embedding_dim=args.dim,
        dropout=args.dropout,
        task="multi_task",
        use_moe=bool(args.use_moe)
    )

    state_dict = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()

    # ===== 4. 测试集 =====
    _, _, test_loader = seq_dataloader(drug_dataset, batch_size=args.batch_size)

    # ===== 5. 推理 =====
    print("[Step 4] 推理并计算 DDI...")
    all_ddi_rates = []
    all_pred_counts = []

    with torch.no_grad():
        for data in tqdm(test_loader, desc="Inference"):
            if isinstance(data, dict):
                batch_data = data
            else:
                batch_data = data[0]

            output, _ = model(batch_data, task="drug")
            y_prob = torch.sigmoid(output).cpu().numpy()
            idx2token = {v: k for k, v in label_tokenizer.vocabulary.token2idx.items()}

            for i in range(len(batch_data['visit_id'])):
                probs = y_prob[i]
                if args.top_k:
                    top_idx = np.argsort(-probs)[:args.top_k]
                    pred_idx = [idx for idx in top_idx.tolist()
                               if idx in idx2token and idx2token[idx] != '<pad>']
                else:
                    pred = (probs > args.threshold).astype(int)
                    pred_idx = np.where(pred == 1)[0].tolist()

                drug_atcs = [idx2token.get(idx, '') for idx in pred_idx]
                drug_atcs = [a for a in drug_atcs if a and a != '<pad>' and a in atc_to_idx]
                vocab_indices = [atc_to_idx[a] for a in drug_atcs]

                rate = compute_ddi_rate(vocab_indices, ddi_matrix)
                all_ddi_rates.append(rate)
                all_pred_counts.append(len(vocab_indices))

    # ===== 6. 输出 =====
    total_pairs = sum(n * (n - 1) / 2 for n in all_pred_counts)
    total_dd_pairs = sum(rate * n * (n - 1) / 2 for rate, n in zip(all_ddi_rates, all_pred_counts))

    print("\n" + "=" * 60)
    print(f"     DDI 评估结果 ({args.dataset})")
    print("=" * 60)
    print(f"  Checkpoint: {args.checkpoint}")
    print(f"  测试样本数: {len(all_ddi_rates)}")
    print(f"  平均预测药物数: {np.mean(all_pred_counts):.2f}")
    print(f"  总药物对数: {total_pairs:.0f}")
    print(f"  总 DDI 对数: {total_dd_pairs:.0f}")
    print(f"  **DDI Rate: {np.mean(all_ddi_rates):.6f}**")

    os.makedirs('logs', exist_ok=True)
    result_path = 'logs/ddi_eval_result.txt'
    with open(result_path, 'w') as f:
        f.write(f"DDI Evaluation ({args.dataset})\n")
        f.write(f"Checkpoint: {args.checkpoint}\n")
        f.write(f"Threshold: {args.threshold}\n")
        f.write(f"Samples: {len(all_ddi_rates)}\n")
        f.write(f"Avg pred drugs: {np.mean(all_pred_counts):.2f}\n")
        f.write(f"Total pairs: {total_pairs:.0f}\n")
        f.write(f"DDI pairs: {total_dd_pairs:.0f}\n")
        f.write(f"DDI Rate: {np.mean(all_ddi_rates):.6f}\n")
    print(f"  结果已保存: {result_path}")


if __name__ == '__main__':
    main()
