import argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from collections import Counter
import sys
import os
import pandas as pd

# --- 引入项目路径 ---
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from preprocess.data_load import preprocess_data
from Task import initialize_task
from my_baselines.my_baselines import Multi_DT
from pyhealth.metrics import binary_metrics_fn
from utils import set_current_dataset, set_random_seed, seq_dataloader
# 引入 ExpertRouter 中的编码集合
from my_baselines.expert_selectv2 import acute_codes, chronic_codes

def get_predictions(model, test_loader, device, label_tokenizer, task_idx=0, label_key='drugs'):
    """对测试集进行一次完整推理"""
    model.eval()
    all_preds = []
    all_labels = []
    all_raw_samples = []

    with torch.no_grad():
        for data in tqdm(test_loader, desc="Running Inference"):
            if isinstance(data, dict):
                batch_data = data
            else:
                batch_data = data[0]
            
            # 记录原始样本
            batch_size = len(batch_data['visit_id'])
            for i in range(batch_size):
                sample_snapshot = {
                    # 注意：这里的 conditions 是一个 list of lists (visits -> codes)
                    'conditions': batch_data['conditions'][i], 
                }
                all_raw_samples.append(sample_snapshot)

            # 准备标签
            tokenizer = label_tokenizer[0] if isinstance(label_tokenizer, tuple) else label_tokenizer
            
            y_true = np.zeros((batch_size, tokenizer.get_vocabulary_size()))
            for i, codes in enumerate(batch_data[label_key]):
                indices = tokenizer.convert_tokens_to_indices(codes)
                y_true[i, indices] = 1
            all_labels.append(y_true)

            # 模型预测
            if hasattr(model, 'multi_task') and model.multi_task:
                output, _ = model(batch_data, task="drug") 
            else:
                output, _ = model(batch_data)
            
            y_prob = torch.sigmoid(output).cpu().numpy()
            all_preds.append(y_prob)

    return np.concatenate(all_preds), np.concatenate(all_labels), all_raw_samples

def get_unique_codes_for_patient(patient_sample):
    """
    辅助函数：将病人的所有历史就诊记录打平，提取所有唯一的诊断代码
    输入结构: [['c1', 'c2'], ['c3']]
    输出: {'c1', 'c2', 'c3'}
    """
    unique_codes = set()
    # patient_sample['conditions'] 是一个 visit 列表
    for visit in patient_sample['conditions']:
        # visit 是一个 code 列表
        for code in visit:
            unique_codes.add(str(code)) # 转字符串确保匹配
    return unique_codes

def analyze_comorbidity(y_pred, y_true, raw_samples):
    """场景1：高共病性分析 (修正：计算唯一疾病代码总数)"""
    print("\n>>> Scenario 1: Comorbidity Analysis")
    
    # 修正：之前统计的是 visit 数量，现在改为统计“去重后的疾病种类数量”
    num_conditions = []
    for s in raw_samples:
        unique_codes = get_unique_codes_for_patient(s)
        num_conditions.append(len(unique_codes))
    
    # 使用分位数划分
    thresholds = np.percentile(num_conditions, [33, 66])
    t1, t2 = thresholds[0], thresholds[1]
    
    indices = {'Low': [], 'Medium': [], 'High': []}
    for i, count in enumerate(num_conditions):
        if count <= t1:
            indices['Low'].append(i)
        elif count <= t2:
            indices['Medium'].append(i)
        else:
            indices['High'].append(i)
            
    print(f"Thresholds (#Unique Codes): Low <= {t1}, {t1} < Med <= {t2}, High > {t2}")
    
    results = {}
    for group, idxs in indices.items():
        if len(idxs) == 0: continue
        sub_pred = y_pred[idxs]
        sub_true = y_true[idxs]
        metrics = binary_metrics_fn(sub_true.ravel(), sub_pred.ravel(), metrics=["f1", "jaccard", "roc_auc", "pr_auc"])
        results[group] = metrics
        print(f"Group {group} (n={len(idxs)}): F1={metrics['f1']:.4f}, Jaccard={metrics['jaccard']:.4f}")
    
    return results

def analyze_rare_disease(y_pred, y_true, raw_samples, dataset_full):
    """场景2：罕见病分析 (修正：解决 unhashable list 错误)"""
    print("\n>>> Scenario 2: Rare Disease Analysis")
    
    # 1. 统计全局疾病频率
    all_codes = []
    for s in dataset_full: 
        if 'conditions' in s:
            # s['conditions'] 是 visit list
            for visit in s['conditions']:
                for code in visit:
                    all_codes.append(str(code))
    
    counts = Counter(all_codes)
    sorted_codes = counts.most_common()
    num_types = len(sorted_codes)
    rare_threshold_idx = int(num_types * 0.8) # 定义后20%为罕见
    rare_codes = set([c for c, _ in sorted_codes[rare_threshold_idx:]])
    
    print(f"Identified {len(rare_codes)} rare codes (Tail 20%).")
    
    indices = {'Has_Rare': [], 'No_Rare': []}
    for i, s in enumerate(raw_samples):
        has_rare = False
        # 【修正点】打平两层列表
        unique_patient_codes = get_unique_codes_for_patient(s)
        
        for code in unique_patient_codes:
            if code in rare_codes:
                has_rare = True
                break
        
        if has_rare:
            indices['Has_Rare'].append(i)
        else:
            indices['No_Rare'].append(i)
            
    results = {}
    for group, idxs in indices.items():
        if len(idxs) == 0: continue
        sub_pred = y_pred[idxs]
        sub_true = y_true[idxs]
        metrics = binary_metrics_fn(sub_true.ravel(), sub_pred.ravel(), metrics=["f1", "jaccard", "roc_auc", "pr_auc"])
        results[group] = metrics
        print(f"Group {group} (n={len(idxs)}): F1={metrics['f1']:.4f}, Jaccard={metrics['jaccard']:.4f}")
        
    return results

def analyze_acute_chronic(y_pred, y_true, raw_samples):
    """场景3：急/慢性主导分析 (修正：打平列表)"""
    print("\n>>> Scenario 3: Acute vs. Chronic Analysis")
    
    indices = {'Acute_Dominant': [], 'Chronic_Dominant': []}
    
    for i, s in enumerate(raw_samples):
        n_acute = 0
        n_chronic = 0
        # 【修正点】遍历每个 visit 中的每个 code
        for visit in s['conditions']:
            for code in visit:
                c_str = str(code)
                if c_str in acute_codes:
                    n_acute += 1
                if c_str in chronic_codes: 
                    n_chronic += 1
        
        # 避免分母为0或两者都为0的情况
        if n_acute == 0 and n_chronic == 0:
            # 如果没有匹配到任何已知急慢性，可以归为 Chronic (默认) 或跳过
            indices['Chronic_Dominant'].append(i)
        elif n_acute >= n_chronic:
            indices['Acute_Dominant'].append(i)
        else:
            indices['Chronic_Dominant'].append(i)
            
    results = {}
    for group, idxs in indices.items():
        if len(idxs) == 0: continue
        sub_pred = y_pred[idxs]
        sub_true = y_true[idxs]
        metrics = binary_metrics_fn(sub_true.ravel(), sub_pred.ravel(), metrics=["f1", "jaccard", "roc_auc", "pr_auc"])
        results[group] = metrics
        print(f"Group {group} (n={len(idxs)}): F1={metrics['f1']:.4f}, Jaccard={metrics['jaccard']:.4f}")
        
    return results

def main(args):
    # 强制 MIMIC-3
    set_current_dataset('mimic3')
    set_random_seed(args.seed)
    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")

    print("Loading Data Metadata...")
    drug_dataset = preprocess_data(args, task="drug_rec_ts")
    Tokenizers_visit_drug, Tokenizers_monitor_drug, label_tokenizer_drug, label_size_drug = \
        initialize_task(drug_dataset, argparse.Namespace(task="drug_rec"))
    
    diag_dataset = preprocess_data(args, task="diag_pred_ts")
    _, _, _, label_size_diag = \
        initialize_task(diag_dataset, argparse.Namespace(task="diag_pred"))
    
    print(f"Label Sizes -> Drug: {label_size_drug}, Diag: {label_size_diag}")

    _, _, test_loader = seq_dataloader(drug_dataset, batch_size=args.batch_size)

    print("Initializing Model...")
    dummy_tokenizer = Tokenizers_visit_drug 
    
    model = Multi_DT(
        Tokenizers_visit_event=(Tokenizers_visit_drug, dummy_tokenizer), 
        Tokenizers_monitor_event=(Tokenizers_monitor_drug, dummy_tokenizer),
        output_size=(label_size_drug, label_size_diag), 
        device=device,
        embedding_dim=args.dim,
        dropout=args.dropout,
        task="multi_task",
        use_moe=True
    )

    ckpt_path = './logs/Multi_DT_multi_task_mimic3_16 _2025-11-10_00-41-05_batch_size16_lr5e-4_dim128_dropout0.6_gamma0.2_step37_datasetmimic3/best_model.ckpt'
    
    print(f"Loading Checkpoint: {ckpt_path}")
    if os.path.exists(ckpt_path):
        state_dict = torch.load(ckpt_path, map_location=device)
        try:
            model.load_state_dict(state_dict, strict=False)
            print("Successfully loaded model.")
        except Exception as e:
            print(f"Error loading model: {e}")
            return
    else:
        print("Error: Checkpoint not found!")
        return

    model.to(device)

    print("Running Inference...")
    y_pred, y_true, raw_samples = get_predictions(model, test_loader, device, (label_tokenizer_drug, None), task_idx=0)

    # 运行分析
    results_comorbidity = analyze_comorbidity(y_pred, y_true, raw_samples)
    results_rare = analyze_rare_disease(y_pred, y_true, raw_samples, drug_dataset)
    results_ac = analyze_acute_chronic(y_pred, y_true, raw_samples)

    print("\nSaving results to rq4_results.csv...")
    rows = []
    def add_rows(res_dict, scenario):
        for group, metrics in res_dict.items():
            row = {'Scenario': scenario, 'Group': group}
            row.update(metrics)
            rows.append(row)
    add_rows(results_comorbidity, 'Comorbidity')
    add_rows(results_rare, 'Rare_Disease')
    add_rows(results_ac, 'Acute_Chronic')
    
    df = pd.DataFrame(rows)
    df.to_csv('rq4_results.csv', index=False)
    print(df)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="mimic3")
    
    parser.add_argument('--task', type=str, default="multi_task") 
    parser.add_argument('--model', type=str, default="Multi_DT")
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--seed', type=int, default=222)
    parser.add_argument('--notes', type=str, default="") 
    
    parser.add_argument("--trans_num_heads", type=int, default=4)
    parser.add_argument("--trans_num_layers", type=int, default=4)
    parser.add_argument('--test_epochs', type=int, default=10)
    parser.add_argument('--developer', type=bool, default=False)
    parser.add_argument('--test', type=bool, default=True)
    parser.add_argument("--scheduler", type=bool, default=True)
    parser.add_argument("--gamma", type=float, default=0.2)
    parser.add_argument("--step_size", type=int, default=37)
    
    args = parser.parse_args()
    main(args)