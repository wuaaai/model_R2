import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

def draw_confusion_case():
    # ================= 1. 数据准备 =================
    # 场景：COPD (呼吸) + Heart Failure (循环)
    # 共同症状：Dyspnea (呼吸困难) -> 导致 Baseline 混淆
    
    expert_labels = [f"E{i}" for i in range(10)]
    # E6 = Heart (Circulatory), E7 = Lung (Respiratory)
    
    # Baseline: 发生混淆，将呼吸困难完全归因为 COPD (E7)，忽略了 E6
    weights_base = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.05, 0.85, 0.02, 0.02] 
    
    # ExpertCare: 成功解耦，识别出呼吸困难的双重来源 (E6 + E7)
    weights_ours = [0.01, 0.01, 0.01, 0.01, 0.01, 0.01, 0.45, 0.45, 0.02, 0.02]

    # ================= 2. 绘图配置 (顶刊风格) =================
    fig, ax = plt.subplots(figsize=(15, 6.5))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis('off') # 关闭坐标轴，全自定义绘制

    # 字体与颜色
    FONT_TITLE = {'fontname': 'DejaVu Sans', 'weight': 'bold', 'size': 14, 'color': '#333333'}
    FONT_TEXT = {'fontname': 'DejaVu Sans', 'size': 11}
    COLOR_OURS = '#1F77B4'  # 经典蓝
    COLOR_BASE = '#BDBDBD'  # 灰色
    COLOR_RISK = '#D62728'  # 警示红
    COLOR_SAFE = '#2CA02C'  # 安全绿

    # -------------------------------------------------------
    # 区域 1: Clinical Input (The Ambiguity)
    # -------------------------------------------------------
    ax.text(16, 92, "Patient Clinical Context", ha='center', **FONT_TITLE)
    
    # 背景框
    rect_in = patches.FancyBboxPatch((2, 10), 28, 75, boxstyle="round,pad=1", fc="#FFF3E0", ec="#FF9800", lw=2)
    ax.add_patch(rect_in)
    
    # 内容
    ax.text(16, 75, "Ambiguous Symptom", ha='center', color="#E65100", weight='bold', size=11)
    ax.text(16, 68, "Dyspnea (786.05)\n(Shortness of Breath)", ha='center', size=10, style='italic')
    
    ax.arrow(16, 62, 0, -4, head_width=1, head_length=2, fc='orange', ec='orange')
    
    ax.text(16, 50, "Medical History (Chronic)", ha='center', color="#5D4037", weight='bold', size=10)
    ax.text(16, 43, "• COPD (496)", ha='center', size=10)
    
    ax.text(16, 28, "Current Admission (Acute)", ha='center', color="#D84315", weight='bold', size=10)
    ax.text(16, 21, "• Acute Heart Failure (428.0)", ha='center', size=10)

    # -------------------------------------------------------
    # 区域 2: Expert Activation (The Mechanism)
    # -------------------------------------------------------
    ax.text(50, 92, "Expert Attention Distribution", ha='center', **FONT_TITLE)
    
    # 嵌入子图绘制柱状图
    ax_bar = fig.add_axes([0.35, 0.15, 0.25, 0.68])
    y_pos = np.arange(len(expert_labels))
    h = 0.35
    
    # 绘制双柱
    ax_bar.barh(y_pos + h/2, weights_ours, h, label='ExpertCare (Ours)', color=COLOR_OURS, alpha=0.9)
    ax_bar.barh(y_pos - h/2, weights_base, h, label='Baseline', color=COLOR_BASE, alpha=0.6)
    
    # 标注 E6 和 E7
    labels = [f"E{i}" for i in range(10)]
    labels[6] = "E6 (Heart)"
    labels[7] = "E7 (Lung)"
    
    ax_bar.set_yticks(y_pos)
    ax_bar.set_yticklabels(labels, fontsize=10, fontweight='bold')
    ax_bar.legend(loc='lower right', fontsize=9)
    ax_bar.set_xlabel("Attention Weight", fontsize=10)
    ax_bar.set_xlim(0, 1.0)
    ax_bar.grid(axis='x', linestyle='--', alpha=0.3)
    
    # **高亮差异**：圈出 Baseline 缺失的 E6
    rect_miss = patches.Rectangle((0, 5.6), 0.15, 0.8, linewidth=2, edgecolor=COLOR_RISK, facecolor='none', linestyle='--')
    ax_bar.add_patch(rect_miss)
    ax_bar.text(0.2, 6, "Domain Confusion:\nBaseline ignores Heart!", color=COLOR_RISK, fontsize=10, fontweight='bold', va='center')

    # -------------------------------------------------------
    # 区域 3: Prediction Output (The Outcome)
    # -------------------------------------------------------
    ax.text(84, 92, "Prescription Decision", ha='center', **FONT_TITLE)

    # Ours Output
    rect_ours = patches.FancyBboxPatch((68, 52), 30, 33, boxstyle="round,pad=0.5", fc="#E3F2FD", ec=COLOR_OURS, lw=2)
    ax.add_patch(rect_ours)
    ax.text(83, 78, "ExpertCare Output", ha='center', color=COLOR_OURS, weight='bold', size=11)
    
    ax.text(70, 70, "✔ Albuterol (for Lung)", color="black", size=10)
    ax.text(70, 62, "✔ Furosemide (for Heart)", color=COLOR_SAFE, weight='bold', size=10) 
    ax.text(96, 62, "(Captured)", ha='right', color=COLOR_SAFE, size=9)

    # Baseline Output
    rect_base = patches.FancyBboxPatch((68, 10), 30, 33, boxstyle="round,pad=0.5", fc="#F5F5F5", ec="gray", lw=2)
    ax.add_patch(rect_base)
    ax.text(83, 36, "Baseline Output", ha='center', color="gray", weight='bold', size=11)
    
    ax.text(70, 28, "✔ Albuterol (for Lung)", color="black", size=10)
    ax.text(70, 20, "✗ Furosemide (Missed!)", color=COLOR_RISK, weight='bold', size=10)
    ax.text(96, 20, "(Critical Error)", ha='right', color=COLOR_RISK, size=9, weight='bold')

    # -------------------------------------------------------
    # 连接箭头 (Flow)
    # -------------------------------------------------------
    style = "Simple, tail_width=0.5, head_width=4, head_length=8"
    kw = dict(arrowstyle=style, color="#90A4AE")
    
    # Input -> Bar
    arr1 = patches.FancyArrowPatch((33, 50), (37, 50), **kw)
    ax.add_patch(arr1)
    
    # Bar -> Output
    arr2 = patches.FancyArrowPatch((63, 50), (67, 65), **kw) # To Ours
    arr3 = patches.FancyArrowPatch((63, 50), (67, 30), **kw) # To Baseline
    ax.add_patch(arr2)
    ax.add_patch(arr3)

    plt.tight_layout()
    plt.savefig('Case_Study_Domain_Confusion.pdf', dpi=300)
    print("图表已生成：Case_Study_Domain_Confusion.pdf")
    plt.show()

if __name__ == "__main__":
    draw_confusion_case()