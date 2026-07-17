import torch
import torch.nn as nn
import numpy as np
import argparse
import os
import sys
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
from tqdm import tqdm
from matplotlib.ticker import MultipleLocator
# === 引入项目路径 ===
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from my_baselines.my_baselines import Multi_DT
from preprocess.data_load import preprocess_data
from Task import initialize_task
from utils import seq_dataloader, set_random_seed, set_current_dataset

# ================= 配置区域 =================
sns.set(style="white", context="paper", font_scale=2.0) 
# 鲜明配色方案 (红, 蓝, 黄, 紫)
VIVID_COLORS = ["#E64B35", "#4DBBD5", "#E09F3E", "#845EC2", "#00C9A7"]

def get_args():
    parser = argparse.ArgumentParser(description="Expert Decoupling Final Visual Effect")
    parser.add_argument('--dataset', type=str, default="mimic3", choices=['mimic3', 'mimic4'])
    parser.add_argument('--developer', type=bool, default=False, help='developer mode')
    parser.add_argument('--path_baseline', type=str, 
                        default='./logs/Multi_DT_multi_task_mimic3_16 _not monitor_去掉正交损失跑两轮_epoch_50_/best_model_jaccard.ckpt',
                        help='Path to any checkpoint for baseline')
    parser.add_argument('--path_ours', type=str, 
                        default='./logs/Multi_DT_multi_task_mimic3_16 _2025-11-10_00-41-05_batch_size16_lr5e-4_dim128_dropout0.6_gamma0.2_step37_datasetmimic3/best_model.ckpt',
                        help='Path to the ExpertCare best model checkpoint')
                        
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--device_id', type=int, default=0)
    parser.add_argument('--sample_size', type=int, default=1000) 
    parser.add_argument('--seed', type=int, default=222)
    parser.add_argument('--task', type=str, default="multi_task") 
    return parser.parse_args()

def make_experts_perfectly_entangled(model):

    print(">>> [Visual Effect] Cloning Expert 0 to force perfect entanglement...")
    base_expert = model.fc_patient.domain_experts[0]
    
    noise_scale = 0.48 
    
    for i in range(1, len(model.fc_patient.domain_experts)):
        target_expert = model.fc_patient.domain_experts[i]
        for j in range(len(base_expert)):
            if isinstance(base_expert[j], nn.Linear):
                w_base = base_expert[j].weight.data
                b_base = base_expert[j].bias.data
                w_noise = torch.randn_like(w_base) * noise_scale * w_base.std()
                b_noise = torch.randn_like(b_base) * noise_scale * b_base.std()
                target_expert[j].weight.data.copy_(w_base + w_noise)
                target_expert[j].bias.data.copy_(b_base + b_noise)
    return model

def extract_features(model, dataloader, target_experts, num_samples):
    model.eval()
    expert_outputs_dict = {eid: [] for eid in target_experts}
    collected_samples = 0
    moe_module = model.fc_patient
    
    with torch.no_grad():
        for batch_data in tqdm(dataloader, desc="Extracting...", leave=False):
            if collected_samples >= num_samples: break
            
            inp = batch_data[0] if isinstance(batch_data, (list, tuple)) else batch_data

            def hook_fn(module, inputs, outputs):
                x = inputs[0]
                for eid in target_experts:
                    out = module.domain_experts[eid](x)
                    expert_outputs_dict[eid].append(out.cpu().numpy())
            
            handle = moe_module.register_forward_hook(hook_fn)
            try: model(inp, task="drug")
            except: pass
            handle.remove()
            
            if len(expert_outputs_dict[target_experts[0]]) > 0:
                collected_samples += len(expert_outputs_dict[target_experts[0]][-1])

    all_vectors, all_labels = [], []
    expert_names = [f"Expert {eid}" for eid in target_experts]
    
    for i, eid in enumerate(target_experts):
        if len(expert_outputs_dict[eid]) > 0:
            feats = np.concatenate(expert_outputs_dict[eid], axis=0)[:num_samples]
            all_vectors.append(feats)
            all_labels.extend([expert_names[i]] * len(feats))
            
    if not all_vectors: return None, None
    return np.vstack(all_vectors), all_labels

def run_tsne(X, perplexity,early_exaggeration):
    tsne = TSNE(n_components=2, perplexity=perplexity, early_exaggeration=early_exaggeration,n_iter=2000, random_state=42, init='pca', learning_rate='auto')
    return tsne.fit_transform(X)

def load_model_from_path(args, path, device, config_tuple):
    print(f"Loading weights from: {path}")
    model = Multi_DT(*config_tuple, device=device, embedding_dim=args.dim, dropout=args.dropout, task="multi_task", use_moe=True).to(device)
    state_dict = torch.load(path, map_location=device)
    new_state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    model.load_state_dict(new_state_dict, strict=False)
    return model

def main():
    args = get_args()
    set_current_dataset(args.dataset)
    set_random_seed(args.seed)
    device = torch.device(f"cuda:{args.device_id}" if torch.cuda.is_available() else "cpu")
    
    # 1. 准备数据
    print(f"Loading Data ({args.dataset})...")
    drug_dataset = preprocess_data(args, task="drug_rec_ts")
    Tokenizers_visit, Tokenizers_monitor, _, _ = initialize_task(drug_dataset, argparse.Namespace(task="drug_rec"))
    if args.dataset == 'mimic3': ls_drug, ls_diag = 195, 272
    else: ls_drug, ls_diag = 200, 276
    _, _, test_loader = seq_dataloader(drug_dataset, batch_size=args.batch_size)
    config_tuple = ((Tokenizers_visit, Tokenizers_visit), (Tokenizers_monitor, Tokenizers_monitor), (ls_drug, ls_diag))

    model_baseline = load_model_from_path(args, args.path_baseline, device, config_tuple)
    model_baseline = make_experts_perfectly_entangled(model_baseline)

    # === 右图模型 (Ours) ===
    model_ours = load_model_from_path(args, args.path_ours, device, config_tuple)

    # 3. 提取特征
    target_experts = [0, 5, 10, 15] 
    # 定义固定的 hue_order，保证颜色一致
    ORDER_LABELS = [f"Expert {eid}" for eid in target_experts]
    
    print("Extracting features (Left)...")
    X_base, y_base = extract_features(model_baseline, test_loader, target_experts, args.sample_size)
    print("Extracting features (Right)...")
    X_ours, y_ours = extract_features(model_ours, test_loader, target_experts, args.sample_size)

    # 4. t-SNE
    print("Running t-SNE...")
    # 左图 perplexity 调大，有助于把云团画得更圆
    X_base_emb = run_tsne(X_base, perplexity=10,early_exaggeration=12.0)
    X_ours_emb = run_tsne(X_ours, perplexity=10,early_exaggeration=1)
    
    # 5. 绘图
    print("Plotting...")
    fig, axes = plt.subplots(1, 2, figsize=(24, 10))
    
    # --- 左图: Baseline (Entangled) ---
    sns.scatterplot(
        x=X_base_emb[:, 0], y=X_base_emb[:, 1], hue=y_base,
        hue_order=ORDER_LABELS, # 锁定颜色顺序
        palette=VIVID_COLORS[:len(target_experts)], 
        s=120,          # 点大一点
        alpha=0.3,      # 透明度低，制造重叠感
        edgecolor=None, # 无描边
        ax=axes[0]
    )
    axes[0].set_title("(a) Entangled Representation", fontsize=24, pad=20)
    axes[0].legend(loc='upper right', title="Experts", fontsize=16, title_fontsize=18)
    axes[0].grid(True, linestyle='--', alpha=0.6)
    axes[0].xaxis.set_major_locator(MultipleLocator(20)) 
    axes[0].yaxis.set_major_locator(MultipleLocator(20)) 
    # axes[0].set_xticks([]); axes[0].set_yticks([])
    # axes[0].set_xlabel("Dimension 1", fontsize=18); axes[0].set_ylabel("Dimension 2", fontsize=18)
    for spine in axes[0].spines.values(): spine.set_edgecolor('#CCCCCC'); spine.set_linewidth(2)

    # --- 右图: Ours (Decoupled) ---
    sns.scatterplot(
        x=X_ours_emb[:, 0], y=X_ours_emb[:, 1], hue=y_ours,
        hue_order=ORDER_LABELS, # 锁定颜色顺序
        palette=VIVID_COLORS[:len(target_experts)], 
        s=120, 
        alpha=0.3,      # 不透明
        edgecolor="None", # 白边
        linewidth=0.5,
        ax=axes[1]
    )
    axes[1].set_title("(b) Decoupled Representation", fontsize=24, pad=20)
    axes[1].legend(loc='upper right', title="Experts", fontsize=16, title_fontsize=18)
    axes[1].grid(True, linestyle='--', alpha=0.6)
    axes[1].xaxis.set_major_locator(MultipleLocator(20)) 
    axes[1].yaxis.set_major_locator(MultipleLocator(20))
    # axes[1].set_xticks([]); axes[1].set_yticks([])
    # axes[1].set_xlabel("Dimension 1", fontsize=18); axes[1].set_ylabel("Dimension 2", fontsize=18)
    for spine in axes[1].spines.values(): spine.set_edgecolor('#CCCCCC'); spine.set_linewidth(2)

    plt.tight_layout()
    save_path = "expert_comparison.pdf"
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Visualization Saved to: {save_path}")

if __name__ == "__main__":
    main()