import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LogNorm
import os

# ================= 配置区域 =================
# 鲜明配色方案
VIVID_COLORS = ["#E64B35", "#4DBBD5", "#E09F3E", "#845EC2", "#00C9A7"]

# 您的文件路径
MIMIC3_FILE = './co_occurrence_matrix_mimic3.npy'
MIMIC4_FILE = './co_occurrence_matrix_mimic4.npy'
# ===========================================

def create_combined_report(dataset_name, npy_path, output_filename):
    print(f"正在处理 {dataset_name}...")
    
    if not os.path.exists(npy_path):
        print(f"❌ 错误: 找不到文件 {npy_path}")
        return

    # 1. 加载数据
    matrix = np.load(npy_path)
    
    # 2. 创建画布：1行2列
    # figsize=(宽, 高) -> 增加宽度以容纳两个图
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    
    # ================= 左图：分布折线图 =================
    # 计算总激活频率
    distribution = matrix.sum(axis=1)
    top_10_dist = distribution[:10]
    x_axis = range(1, 11) # X轴从1开始
    
    axes[0].plot(x_axis, top_10_dist, color=VIVID_COLORS[0], marker='o', linewidth=3, markersize=9)
    axes[0].fill_between(x_axis, top_10_dist, color=VIVID_COLORS[0], alpha=0.15)
    
    # 标注数值
    for x, y in zip(x_axis, top_10_dist):
        axes[0].text(x, y + max(top_10_dist)*0.02, f'{int(y)}', 
                     ha='center', va='bottom', fontsize=10, fontweight='bold', color='#333333')
    
    axes[0].set_title(f'(c) Expert Distribution (Top 10)\n{dataset_name}', fontsize=24, pad=20)
    axes[0].set_xlabel('Expert ID', fontsize=12)
    axes[0].set_ylabel('Activation Frequency', fontsize=12)
    axes[0].set_xticks(x_axis)
    axes[0].grid(True, linestyle='--', alpha=0.5)

    # ================= 右图：共现热力图 =================
    # 截取 Top 10 子矩阵
    sub_matrix = matrix[:10, :10].copy()
    # 对角线置零
    np.fill_diagonal(sub_matrix, 0)
    # 标签
    labels = [f"Expert {i}" for i in range(1, 11)]
    # 数据预处理 (+1 防止 log(0))
    plot_data = sub_matrix + 1
    
    sns.heatmap(
        plot_data,
        xticklabels=labels,
        yticklabels=labels,
        norm=LogNorm(),        # 对数刻度
        cmap='Spectral_r',     # 光谱色反转
        annot=False,            # 显示数字
        fmt='.0f',             # 整数格式
        annot_kws={"size": 8}, # 数字字体大小
        cbar_kws={'label': 'Co-occurrence (Log Scale)', 'shrink': 0.8}, # 调整colorbar大小
        linewidths=1,
        linecolor='white',
        square=True,
        ax=axes[1]             # 画在右边的子图上
    )
    
    axes[1].set_title(f'(d) Co-occurrence Patterns (Top 10)\n{dataset_name}', fontsize=24, pad=20)
    axes[1].set_xlabel('Co-occurring Expert ID', fontsize=12)
    axes[1].set_ylabel('Source Expert ID', fontsize=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)

    # ================= 保存 =================
    plt.tight_layout() # 自动调整布局防止重叠
    plt.savefig(output_filename, dpi=300)
    plt.close()
    print(f"✅ 成功生成报告: {output_filename}")

if __name__ == '__main__':
    # 生成两个数据集的报告
    create_combined_report('MIMIC-III', MIMIC3_FILE, 'MIMIC-III_Analysis_Report.pdf')
    create_combined_report('MIMIC-IV', MIMIC4_FILE, 'MIMIC-IV_Analysis_Report.pdf')