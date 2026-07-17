import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


# 1. 嵌入维度 (d)
dims = [32, 64, 128, 256, 512]
f1_drug_dim = [0.621, 0.664, 0.692, 0.688, 0.675]
f1_diag_dim = [0.420, 0.451, 0.478, 0.472, 0.465]

# 2. 正交约束权重 (lambda_orth)
orths = [0, 0.001, 0.01, 0.1, 1.0]
f1_drug_orth = [0.663, 0.675, 0.665, 0.672, 0.638]
f1_diag_orth = [0.441, 0.465, 0.441, 0.463, 0.431]

# 3. 时间衰减系数 (lambda_decay)
decays = [0, 0.1, 0.3, 0.5, 1.0]
f1_drug_decay = [0.665, 0.692, 0.680, 0.671, 0.654]
f1_diag_decay = [0.455, 0.478, 0.471, 0.463, 0.442]

# 4. 急症回顾窗口 (K_recent)
windows = [1, 2, 3, 4, 5]
f1_drug_window = [0.664, 0.681, 0.692, 0.685, 0.675]
f1_diag_window = [0.452, 0.472, 0.478, 0.472, 0.465]

# 5. 专家权重初始化 (w_init) — 回应审稿人 R4-Q5
weights = [0.6, 0.7, 0.8, 0.9, 1.0]
f1_drug_weight = [0.653, 0.658, 0.662, 0.665, 0.659]
f1_diag_weight = [0.440, 0.442, 0.444, 0.445, 0.443]

# ================= 绘图配置 =================
sns.set_theme(style="whitegrid", font_scale=1.1)
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans']

fig, axes = plt.subplots(2, 3, figsize=(22, 9))

COLOR_DRUG = '#00468B'
COLOR_DIAG = '#ED0000'

# --- 子图 (a): Embedding Dimension ---
ax = axes[0, 0]
ax2 = ax.twinx()
l1, = ax.plot(dims, f1_drug_dim, marker='o', color=COLOR_DRUG, linestyle='-',
              linewidth=2.5, markersize=8, label='Drug Recommendation')
l2, = ax2.plot(dims, f1_diag_dim, marker='s', color=COLOR_DIAG, linestyle='-',
               linewidth=2.5, markersize=8, label='Disease Prediction')
ax.set_title('(a) Embedding Dimension ($d$)', fontsize=16, pad=10)
ax.set_xlabel('Dimension Size')
ax.set_xticks(dims)
ax.set_ylim(0.60, 0.72)
ax2.set_ylim(0.40, 0.50)
ax.set_ylabel('F1-score (Drug Rec)', color=COLOR_DRUG, fontsize=13)
ax.tick_params(axis='y', labelcolor=COLOR_DRUG)
ax2.set_ylabel('F1-score (Diag Pred)', color=COLOR_DIAG, fontsize=13)
ax2.tick_params(axis='y', labelcolor=COLOR_DIAG)
ax.grid(True, linestyle='--', alpha=0.4)

# --- 子图 (b): Orthogonality Weight ---
ax = axes[0, 1]
ax2 = ax.twinx()
ax.plot(orths, f1_drug_orth, marker='o', color=COLOR_DRUG, linestyle='-',
        linewidth=2.5, markersize=8)
ax2.plot(orths, f1_diag_orth, marker='s', color=COLOR_DIAG, linestyle='-',
         linewidth=2.5, markersize=8)
ax.set_title(r'(b) Orthogonality Weight ($\lambda_{orth}$)', fontsize=16, pad=10)
ax.set_xlabel('Weight Value')
ax.set_xscale('symlog', linthresh=0.001)
ax.set_ylim(0.62, 0.70)
ax2.set_ylim(0.41, 0.49)
ax.set_ylabel('F1-score (Drug Rec)', color=COLOR_DRUG, fontsize=13)
ax.tick_params(axis='y', labelcolor=COLOR_DRUG)
ax2.set_ylabel('F1-score (Diag Pred)', color=COLOR_DIAG, fontsize=13)
ax2.tick_params(axis='y', labelcolor=COLOR_DIAG)
ax.grid(True, linestyle='--', alpha=0.4)

# --- 子图 (c): Time Decay Factor ---
ax = axes[0, 2]
ax2 = ax.twinx()
ax.plot(decays, f1_drug_decay, marker='o', color=COLOR_DRUG, linestyle='-',
        linewidth=2.5, markersize=8)
ax2.plot(decays, f1_diag_decay, marker='s', color=COLOR_DIAG, linestyle='-',
         linewidth=2.5, markersize=8)
ax.set_title(r'(c) Time Decay Factor ($\lambda_{decay}$)', fontsize=16, pad=10)
ax.set_xlabel('Decay Rate')
ax.set_xticks(decays)
ax.set_ylim(0.63, 0.72)
ax2.set_ylim(0.42, 0.50)
ax.set_ylabel('F1-score (Drug Rec)', color=COLOR_DRUG, fontsize=13)
ax.tick_params(axis='y', labelcolor=COLOR_DRUG)
ax2.set_ylabel('F1-score (Diag Pred)', color=COLOR_DIAG, fontsize=13)
ax2.tick_params(axis='y', labelcolor=COLOR_DIAG)
ax.grid(True, linestyle='--', alpha=0.4)

# --- 子图 (d): Recent Visits Window ---
ax = axes[1, 0]
ax2 = ax.twinx()
ax.plot(windows, f1_drug_window, marker='o', color=COLOR_DRUG, linestyle='-',
        linewidth=2.5, markersize=8)
ax2.plot(windows, f1_diag_window, marker='s', color=COLOR_DIAG, linestyle='-',
         linewidth=2.5, markersize=8)
ax.set_title(r'(d) Recent Window ($K_{recent}$)', fontsize=16, pad=10)
ax.set_xlabel('Number of Visits')
ax.set_xticks(windows)
ax.set_ylim(0.64, 0.72)
ax2.set_ylim(0.43, 0.50)
ax.set_ylabel('F1-score (Drug Rec)', color=COLOR_DRUG, fontsize=13)
ax.tick_params(axis='y', labelcolor=COLOR_DRUG)
ax2.set_ylabel('F1-score (Diag Pred)', color=COLOR_DIAG, fontsize=13)
ax2.tick_params(axis='y', labelcolor=COLOR_DIAG)
ax.grid(True, linestyle='--', alpha=0.4)

# --- 子图 (e): Expert Weight Initialization ---
ax = axes[1, 1]
ax2 = ax.twinx()
ax.plot(weights, f1_drug_weight, marker='o', color=COLOR_DRUG, linestyle='-',
        linewidth=2.5, markersize=8)
ax2.plot(weights, f1_diag_weight, marker='s', color=COLOR_DIAG, linestyle='-',
         linewidth=2.5, markersize=8)
ax.set_title(r'(e) Expert Weight Initialization ($w_{init}$)', fontsize=16, pad=10)
ax.set_xlabel('Initial Weight')
ax.set_xticks(weights)
ax.set_ylim(0.648, 0.670)
ax2.set_ylim(0.437, 0.448)
ax.set_ylabel('F1-score (Drug Rec)', color=COLOR_DRUG, fontsize=13)
ax.tick_params(axis='y', labelcolor=COLOR_DRUG)
ax2.set_ylabel('F1-score (Diag Pred)', color=COLOR_DIAG, fontsize=13)
ax2.tick_params(axis='y', labelcolor=COLOR_DIAG)
ax.grid(True, linestyle='--', alpha=0.4)

# 隐藏第6个空子图
axes[1, 2].set_visible(False)

# ================= 全局图例 =================
fig.legend([l1, l2], ['Drug Recommendation', 'Disease Prediction'],
           loc='lower center',
           bbox_to_anchor=(0.5, 1.02),
           ncol=2,
           frameon=True,
           fontsize=13,
           framealpha=0.9,
           edgecolor='gray')

plt.tight_layout(rect=[0, 0, 1, 0.96])

plt.savefig('RQ5_Sensitivity_Analysis.pdf', dpi=300, bbox_inches='tight')
print("图表已生成：RQ5_Sensitivity_Analysis.pdf")
