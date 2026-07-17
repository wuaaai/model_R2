import argparse
import os
import sys
from tqdm import tqdm
from collections import Counter  # 引入计数器

# 1. 将项目根目录添加到路径，确保能导入项目中的模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils import seq_dataloader, set_current_dataset
from preprocess.data_load import preprocess_data

# 导入你的专家路由模块和定义的急/慢性病集合
try:
    # 尝试从 my_baselines 导入
    from my_baselines.expert_selectv2 import ExpertRouter, acute_codes, chronic_codes
except ImportError:
    try:
        # 尝试直接导入
        from expert_selectv2 import ExpertRouter, acute_codes, chronic_codes
    except ImportError:
        print("Error: 无法找到 ExpertRouter。请确保 my_baselines/expert_selectv2.py 存在。")
        sys.exit(1)

def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="mimic3", choices=['mimic3', 'mimic4'])
    parser.add_argument('--task', type=str, default="drug_rec_ts", help='使用 drug_rec_ts 任务以获取完整的诊断和药物数据')
    parser.add_argument('--batch_size', type=int, default=1, help='保持为1以便逐个病人处理')
    parser.add_argument('--output_file', type=str, default="patient_expert_assignment.txt", help='结果保存路径')
    
    # 下面这些参数主要是为了满足 preprocess_data 的接口要求
    parser.add_argument('--dim', type=int, default=128)
    parser.add_argument('--dropout', type=float, default=0.6)
    parser.add_argument('--test_epochs', type=int, default=10)
    parser.add_argument('--developer', type=bool, default=False)
    return parser.parse_args()

def main(args):
    # 设置全局数据集变量
    set_current_dataset(args.dataset)
    
    print(f"Loading dataset: {args.dataset} ...")
    dataset = preprocess_data(args, task=args.task)
    
    # 获取测试集 Loader
    _, _, test_loader = seq_dataloader(dataset, batch_size=1)
    
    print("Initializing ExpertRouter (Rule-based)...")
    
    # 根据数据集确定专家总数，用于后续统计覆盖率
    if args.dataset == 'mimic3':
        num_total_experts = 19
    else:
        num_total_experts = 22

    router = ExpertRouter(
        acute_codes_set=acute_codes, 
        chronic_codes_set=chronic_codes,
        recent_k=3,
        decay_lambda=0.1
    )
    
    print(f"Processing {len(test_loader)} patients...")
    print(f"Saving results to: {args.output_file}")
    
    # === 新增：初始化统计计数器 ===
    expert_stats = Counter()
    
    with open(args.output_file, 'w', encoding='utf-8') as f:
        # 1. 写入病人明细表头
        f.write("【Part 1: 病人专家分配明细 / Patient Assignment Records】\n")
        f.write(f"{'Patient_ID':<12} | {'Visit_Count':<12} | {'Assigned_Experts (Top-4)':<25} | {'Last_Visit_Diagnoses (ICD/CCS)'}\n")
        f.write("-" * 120 + "\n")
        
        for idx, batch_data in enumerate(tqdm(test_loader)):
            # 获取该病人的完整诊断历史
            patient_conditions = batch_data['conditions'][0]
            
            # === 调用 ExpertRouter ===
            selected_experts = router.select_experts(
                patient_conditions, 
                top_k_chronic=2, 
                top_k_acute=2, 
                deduplicate=True, 
                ensure_length=True
            )
            
            # === 新增：更新统计数据 ===
            # 统计这 4 个专家被选中的次数
            expert_stats.update(selected_experts)
            
            # 获取最后一次就诊的诊断
            last_visit = patient_conditions[-1] if len(patient_conditions) > 0 else []
            
            # 格式化数据
            experts_str = str(selected_experts)
            # 诊断码只取前5个，防止太长
            diagnoses_str = ", ".join(last_visit[:5]) 
            if len(last_visit) > 5: diagnoses_str += "..."
            
            # 写入一行记录
            line = f"Patient_{idx:<4} | {len(patient_conditions):<12} | {experts_str:<25} | {diagnoses_str}\n"
            f.write(line)

        # ==========================================
        # 2. 写入专家分布统计分析
        # ==========================================
        f.write("\n" + "="*100 + "\n")
        f.write("【Part 2: 专家分布统计分析 / Expert Distribution Analysis】\n")
        f.write("说明: 统计所有病人的 Top-4 专家分配情况，反映各医学领域在该数据集中的普遍程度。\n")
        f.write("="*100 + "\n\n")
        
        # 计算总分配次数 (病人数量 * 4)
        total_assignments = sum(expert_stats.values())
        
        f.write(f"总计分配 slots: {total_assignments}\n")
        f.write(f"涉及专家总数: {len(expert_stats)} / {num_total_experts}\n")
        if len(expert_stats) < num_total_experts:
            missing = set(range(num_total_experts)) - set(expert_stats.keys())
            f.write(f"未被激活的冷门专家 ID: {missing}\n")
            
        f.write("\n")
        f.write(f"{'Rank':<6} | {'Expert_ID':<10} | {'Count':<8} | {'Percentage':<12} | {'Distribution Bar'}\n")
        f.write("-" * 100 + "\n")
        
        # 获取排序后的列表 (按频率从高到低)
        sorted_experts = expert_stats.most_common()
        
        for rank, (eid, count) in enumerate(sorted_experts):
            percentage = (count / total_assignments) * 100
            
            # 制作一个简单的 ASCII 柱状图
            # 例如 30% -> ############### (15个#)
            bar_length = int(percentage / 2) 
            bar_chart = "#" * bar_length
            
            f.write(f"{rank+1:<6} | {eid:<10} | {count:<8} | {percentage:6.2f}%      | {bar_chart}\n")
            
    print(f"Done! 详细记录及统计分布已保存至: {args.output_file}")

if __name__ == '__main__':
    args = get_args()
    main(args)