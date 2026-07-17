import matplotlib
matplotlib.use('Agg') # 防止无响应

import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

print(">>> 正在初始化数据...")

# ==========================================
# 1. 数据准备 (保持不变)
# ==========================================

# --- Disease Prediction (7 Models) ---
dis_models = ['RETAIN (2016)', 'Transformer (2017)', 'KAME (2018)', 'StageNet (2020)', 'Trans (2024)', 'REFINE (2024)', 'Ours']
# 注意：为了画图顺序是从上到下，我们需要把列表逆序，或者画图时逆序
# 这里我们在画图时处理
dis_metrics = ['EventAcc@10', 'EventAcc@20', 'EventAcc@30', 'ClinicalAcc@10', 'ClinicalAcc@20', 'ClinicalAcc@30']

# MIMIC-III Values
dis_m3_data = {
    'EventAcc@10': [22.79, 21.66, 24.90, 26.50, 25.31, 23.61, 29.56],
    'EventAcc@20': [25.58, 24.19, 25.32, 27.51, 28.02, 25.90, 33.10],
    'EventAcc@30': [26.23, 26.07, 27.91, 28.89, 29.77, 27.75, 34.95],
    'ClinicalAcc@10': [30.80, 30.26, 32.50, 33.80, 35.10, 33.14, 40.97],
    'ClinicalAcc@20': [25.70, 25.13, 26.97, 29.91, 29.16, 27.29, 33.90],
    'ClinicalAcc@30': [26.61, 26.47, 27.28, 30.72, 30.40, 28.62, 35.07]
}

# MIMIC-IV Values
dis_m4_data = {
    'EventAcc@10': [21.10, 20.86, 25.00, 27.41, 27.33, 27.15, 28.30],
    'EventAcc@20': [23.77, 24.26, 28.82, 29.19, 32.23, 31.72, 33.60],
    'EventAcc@30': [24.22, 26.47, 29.56, 31.37, 34.66, 33.88, 35.76],
    'ClinicalAcc@10': [37.09, 32.36, 34.54, 38.63, 42.95, 42.29, 44.18],
    'ClinicalAcc@20': [26.20, 24.89, 27.66, 29.57, 34.20, 32.80, 34.81],
    'ClinicalAcc@30': [27.67, 25.79, 28.71, 31.03, 34.74, 33.33, 35.22]
}

# --- Drug Recommendation (11 Models) ---
drug_models = ['RETAIN (2016)', 'Transformer (2017)', 'Grasp (2021)', 'GAMENet (2019)', 'SafeDrug (2021)', 'Micron (2021)', 'MoleRec (2023)', 'Trans (2024)', 'BiMoRec (2025)', 'CrossMed (2025)', 'Ours']
drug_metrics = ['EventAcc@10', 'EventAcc@20', 'EventAcc@30', 'ClinicalAcc@10', 'ClinicalAcc@20', 'ClinicalAcc@30']

# MIMIC-III Drug Values
drug_m3_data = {
    'EventAcc@30': [46.75, 47.43, 46.71, 47.72, 46.17, 47.67, 49.94, 47.15, 50.96, 47.95, 58.74],
    'EventAcc@40': [51.17, 52.91, 53.28, 54.32, 52.62, 51.87, 58.89, 52.33, 56.17, 53.64, 68.31],
    'EventAcc@50': [56.87, 56.78, 57.66, 58.94, 59.83, 54.75, 61.28, 56.35, 60.69, 58.04, 75.94],
    'ClinicalAcc@30': [64.38, 64.61, 65.48, 66.27, 63.39, 65.55, 65.78, 64.98, 65.87, 64.11, 81.57],
    'ClinicalAcc@40': [64.14, 64.19, 63.54, 64.92, 62.54, 64.69, 65.53, 64.12, 63.73, 63.42, 84.15],
    'ClinicalAcc@50': [64.20, 64.92, 64.76, 65.33, 63.81, 64.70, 65.86, 65.00, 66.00, 65.85, 86.78]
}

# MIMIC-IV Drug Values
drug_m4_data = {
    'EventAcc@30': [44.71, 45.91, 46.16, 47.16, 46.26, 45.58, 47.81, 47.05, 46.05, 48.39, 57.28],
    'EventAcc@40': [49.45, 50.43, 52.03, 54.74, 52.65, 52.11, 52.13, 51.61, 52.96, 53.93, 67.19],
    'EventAcc@50': [52.41, 53.70, 55.04, 56.89, 54.75, 55.31, 57.87, 55.16, 59.03, 58.02, 75.22],
    'ClinicalAcc@30': [61.34, 63.66, 64.07, 65.65, 62.32, 64.54, 64.22, 65.66, 64.90, 66.32, 82.71],
    'ClinicalAcc@40': [64.28, 62.06, 66.09, 66.43, 63.19, 63.24, 64.50, 63.91, 66.85, 65.07, 84.82],
    'ClinicalAcc@50': [63.36, 62.53, 65.05, 66.40, 63.55, 64.25, 65.01, 64.37, 65.86, 65.68, 87.31]
}

# ==========================================
# 2. 绘图设置
# ==========================================
# 颜色设置
colors_dis = ['#5E9FC2', '#35B8CE', '#2ACFC6', '#66E3AC', '#ACF18B', '#F9F871', '#FFD700']
colors_drug = [
    '#488fbf', '#5E9FC2', '#35B8CE', '#2ACFC6', 
    '#66E3AC', '#90eb9d', '#ACF18B', '#cffc81', 
    '#F9F871', '#fce36a', '#FFD700'
]

# 设置画布: 4行 (4个数据集) x 6列 (6个指标)
fig, axes = plt.subplots(4, 6, figsize=(20, 16), dpi=300, sharey=False)
plt.rcParams['font.family'] = 'DejaVu Sans'

# 定义一个通用的绘图函数
def plot_row(row_idx, dataset_name, models, metrics, data_dict, colors):
    # 为了让模型从上到下排列，我们需要在画图时把数据倒过来 (matplotlib barh 默认是从下往上)
    models_reversed = models[::-1]
    colors_reversed = colors[::-1]
    
    # 遍历该行的6个指标
    for col_idx, metric in enumerate(metrics):
        ax = axes[row_idx, col_idx]
        values = data_dict[metric]
        values_reversed = values[::-1] # 数据也要倒过来匹配模型
        
        # 绘制水平条形图
        bars = ax.barh(models_reversed, values_reversed, color=colors_reversed, height=0.7, edgecolor='white')
        
        # --- 核心样式复刻 ---
        
        # 1. 模拟灰色标题栏 (Facet Title)
        # 我们用 ax.set_title，但加个背景色让它看起来像个格子
        ax.set_title(metric, fontsize=14, fontweight='bold', 
                     bbox=dict(facecolor='#EAEAEA', edgecolor='none', pad=5), pad=10)
        
        # 2. 坐标轴处理
        ax.set_xlim(0, max(values) * 1.35) # 留足空间写数字
        
        # 只在第一列显示 Y轴标签 (模型名)，其他的隐藏
        if col_idx == 0:
            ax.set_yticklabels(models_reversed, fontsize=11, fontweight='bold')
            # 添加行标题 (数据集名称) 到左侧
            ax.text(-0.6, 0.5, dataset_name, transform=ax.transAxes, 
                    rotation=90, va='center', ha='right', fontsize=16, fontweight='bold')
        else:
            ax.set_yticks([]) # 隐藏刻度
            
        # 3. 去掉多余的边框 (Spines)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.spines['left'].set_visible(col_idx == 0) # 只有第一列保留左轴线
        ax.spines['bottom'].set_visible(True)
        
        # 4. 添加数值标签
        for bar in bars:
            width = bar.get_width()
            ax.text(width + 1, bar.get_y() + bar.get_height()/2, 
                    f'{width:.1f}', 
                    va='center', fontsize=9)
        
        # 5. 添加淡色网格
        ax.xaxis.grid(True, linestyle='--', alpha=0.4)

# ==========================================
# 3. 执行绘图
# ==========================================

print(">>> 正在绘制 Disease MIMIC-III ...")
plot_row(0, "Disease\n(MIMIC-III)", dis_models, dis_metrics, dis_m3_data, colors_dis)

print(">>> 正在绘制 Disease MIMIC-IV ...")
plot_row(1, "Disease\n(MIMIC-IV)", dis_models, dis_metrics, dis_m4_data, colors_dis)

print(">>> 正在绘制 Drug MIMIC-III ...")
plot_row(2, "Drug Rec\n(MIMIC-III)", drug_models, drug_metrics, drug_m3_data, colors_drug)

print(">>> 正在绘制 Drug MIMIC-IV ...")
plot_row(3, "Drug Rec\n(MIMIC-IV)", drug_models, drug_metrics, drug_m4_data, colors_drug)


# ==========================================
# 4. 保存
# ==========================================
plt.tight_layout()
# 调整间距：因为手动加了左侧大标题，需要调整左边距
plt.subplots_adjust(left=0.12, wspace=0.1, hspace=0.4)

output_filename = 'result_chart.png'
print(f">>> 正在保存图片到: {output_filename}")
plt.savefig(output_filename, bbox_inches='tight')
print(">>> 完成！")