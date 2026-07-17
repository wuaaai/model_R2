import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# ================= 1. 数据准备 (保持不变) =================
data = {
    'Scenario': ['Comorbidity', 'Comorbidity', 'Comorbidity', 'Rare Disease', 'Rare Disease', 'Temporal Dynamics', 'Temporal Dynamics'],
    'Group': ['Low', 'Medium', 'High', 'Common', 'Rare', 'Acute', 'Chronic'],
    'F1': [0.6593, 0.6525, 0.6787, 0.6653, 0.6463, 0.6916, 0.6627],
    'Jaccard': [0.4917, 0.4842, 0.5137, 0.4985, 0.4774, 0.5286, 0.4955]
}
df = pd.DataFrame(data)

# ================= 2. 绘图配置 =================
sns.set_theme(style="whitegrid", font_scale=1.2)
# 建议使用更通用的字体，避免报错。如果有Times New Roman更好，没有则用无衬线
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['Arial', 'DejaVu Sans', 'Liberation Sans']

COLOR_F1 = "#00458BC8" 
COLOR_JAC = "#EC0000BC"
COLOR_LINK = "#A9A9A9" # 连接线的颜色（灰色）

fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), constrained_layout=True)

scenarios = ['Comorbidity', 'Rare Disease', 'Temporal Dynamics']
titles = ['(a) Comorbidity Complexity', '(b) Rare Disease Robustness', '(c) Temporal Dynamics']

# ================= 3. 循环绘图逻辑 (核心修改) =================
for i, (scenario, title) in enumerate(zip(scenarios, titles)):
    ax = axes[i]
    sub_df = df[df['Scenario'] == scenario].copy()
    
    if scenario == 'Comorbidity':
        sub_df['Group'] = pd.Categorical(sub_df['Group'], categories=['Low', 'Medium', 'High'], ordered=True)
        sub_df = sub_df.sort_values('Group')
    
    # 【修改点1】取消偏移量，让它们在同一条垂直线上
    x_base = np.arange(len(sub_df))
    
    # 【修改点2】绘制连接 F1 和 Jaccard 的垂直线 (Dumbbell connector)
    # zorder=1 确保线在点下面
    ax.vlines(x=x_base, ymin=sub_df['Jaccard'], ymax=sub_df['F1'], 
              color=COLOR_LINK, alpha=0.6, linewidth=4, zorder=1)
    
    # 【修改点3】绘制数据点 (增加边缘色使其更突出)
    # zorder=3 确保点在线上面
    ax.scatter(x_base, sub_df['F1'], color=COLOR_F1, s=150, 
               edgecolor='white', linewidth=1.5, label='F1-score', zorder=3)
    
    ax.scatter(x_base, sub_df['Jaccard'], color=COLOR_JAC, s=150, 
               edgecolor='white', linewidth=1.5, label='Jaccard', zorder=3)
    
    # --- 添加数值标签 (稍微调整位置和字体) ---
    for idx, (f1, jac) in enumerate(zip(sub_df['F1'], sub_df['Jaccard'])):
        # F1 在上方
        ax.text(x_base[idx], f1 + 0.015, f'{f1:.3f}', ha='center', va='bottom', 
                fontsize=11, color=COLOR_F1) # 去掉了粗体，看起来更清爽
        # Jaccard 在下方
        ax.text(x_base[idx], jac - 0.015, f'{jac:.3f}', ha='center', va='top', 
                fontsize=11, color=COLOR_JAC)

    # --- 坐标轴修饰 ---
    ax.set_title(title, fontsize=18, pad=15)
    ax.set_xticks(x_base)
    ax.set_xticklabels(sub_df['Group'], fontsize=16)
    
    # 适当放宽 Y 轴范围，给标签留出空间
    ax.set_ylim(0.45, 0.75) 
    
    if i == 0:
        ax.set_ylabel("Performance Score", fontsize=17)
        # 图例只需要显示一次点即可
        handles, labels = ax.get_legend_handles_labels()
        ax.legend(handles=handles[0:2], labels=labels[0:2], loc='upper left', frameon=True, framealpha=0.95)
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])

    # 网格线稍微淡一点
    ax.grid(axis='y', linestyle='--', alpha=0.4)
    ax.grid(axis='x', visible=False)
    # 隐藏不需要的边框
    sns.despine(left=i!=0, bottom=True) 

# ================= 4. 保存 =================
plt.savefig('RQ4_Dumbbell_Plot.pdf', dpi=300)
plt.show()