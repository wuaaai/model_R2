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


def add_dual_plot(ax, x, y_drug, y_diag, title, xlabel, xticks,
                  drug_ylim, diag_ylim, show_ylabel=False, xscale='linear',
                  tick_fmt=None):
    ax2 = ax.twinx()
    l1, = ax.plot(x, y_drug, marker='o', color=COLOR_DRUG, linestyle='-',
                  linewidth=2.5, markersize=8, label='Drug Recommendation')
    l2, = ax2.plot(x, y_diag, marker='s', color=COLOR_DIAG, linestyle='-',
                   linewidth=2.5, markersize=8, label='Disease Prediction')
    ax.set_title(title, fontsize=16, pad=10)
    ax.set_xlabel(xlabel)
    if xscale == 'symlog':
        ax.set_xscale('symlog', linthresh=0.001)
    else:
        ax.set_xticks(xticks)
    ax.set_ylim(drug_ylim)
    ax2.set_ylim(diag_ylim)
    ax.tick_params(axis='y', labelcolor=COLOR_DRUG)
    ax2.tick_params(axis='y', labelcolor=COLOR_DIAG)
    if show_ylabel:
        ax.set_ylabel('F1-score', fontsize=13)
    if tick_fmt:
        from matplotlib.ticker import FormatStrFormatter
        ax.yaxis.set_major_formatter(FormatStrFormatter(tick_fmt))
        ax2.yaxis.set_major_formatter(FormatStrFormatter(tick_fmt))
    ax.grid(True, linestyle='--', alpha=0.4)
    return l1, l2


# --- (a) Embedding ---
l1, l2 = add_dual_plot(
    axes[0, 0], dims, f1_drug_dim, f1_diag_dim,
    '(a) Embedding Dimension ($d$)', 'Dimension Size', dims,
    (0.60, 0.72), (0.40, 0.50), show_ylabel=True)

# --- (b) Orthogonality ---
add_dual_plot(
    axes[0, 1], orths, f1_drug_orth, f1_diag_orth,
    r'(b) Orthogonality Weight ($\lambda_{orth}$)', 'Weight Value', orths,
    (0.62, 0.70), (0.41, 0.49), xscale='symlog')

# --- (c) Decay ---
add_dual_plot(
    axes[0, 2], decays, f1_drug_decay, f1_diag_decay,
    r'(c) Time Decay Factor ($\tau$)', 'Decay Rate', decays,
    (0.63, 0.72), (0.42, 0.50))

# --- (d) Window ---
add_dual_plot(
    axes[1, 0], windows, f1_drug_window, f1_diag_window,
    r'(d) Recent Window ($w$)', 'Number of Visits', windows,
    (0.64, 0.72), (0.43, 0.50), show_ylabel=True)

# --- (e) Expert Weight ---
add_dual_plot(
    axes[1, 1], weights, f1_drug_weight, f1_diag_weight,
    r'(e) Expert Weight Initialization ($\gamma_{gate}$)', 'Initial Weight', weights,
    (0.648, 0.670), (0.437, 0.448))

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

# 右移 d e 半个子图宽度
shift = (axes[0, 2].get_position().x1 - axes[0, 0].get_position().x0) / 6
for ax in [axes[1, 0], axes[1, 1]]:
    pos = ax.get_position()
    ax.set_position([pos.x0 + shift, pos.y0, pos.width, pos.height])

plt.savefig('RQ5_Sensitivity_Analysis.pdf', dpi=300, bbox_inches='tight')
print("图表已生成：RQ5_Sensitivity_Analysis.pdf")
