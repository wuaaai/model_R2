from pyhealth.medcode import InnerMap, CrossMap
import pandas as pd
import time

def get_all_icd9cm_to_ccscm_mapping():
    """获取所有 ICD9CM 到 CCSCM 的映射并保存到 CSV"""
    
    print("正在加载 ICD9CM 字典...")
    # 1. 加载 ICD9CM 字典
    icd9cm = InnerMap.load("ICD9CM")
    
    print("正在加载 ICD9CM 到 CCSCM 映射工具...")
    # 2. 加载映射工具
    icd9_to_ccs = CrossMap.load("ICD9CM", "CCSCM")
    
    # 3. 获取所有 ICD9CM 代码
    print("正在获取所有 ICD9CM 代码...")
    all_codes = []
    
    # 方法1: 尝试从根节点获取所有后代代码
    try:
        # ICD9CM 的常见根节点
        root_nodes = ["001-999.99", "ICD9CM"]
        for root in root_nodes:
            try:
                descendants = icd9cm.get_descendants(root)
                all_codes.extend(descendants)
                print(f"从根节点 {root} 获取到 {len(descendants)} 个代码")
                break
            except Exception as e:
                print(f"尝试根节点 {root} 失败: {e}")
                continue
    except:
        print("无法通过根节点获取代码，尝试其他方法...")
    
    # 方法2: 如果方法1失败，尝试常见的代码范围
    if not all_codes:
        print("尝试从常见代码范围获取...")
        code_ranges = [
            "001-139.99",  # 传染病和寄生虫病
            "140-239.99",  # 肿瘤
            "240-279.99",  # 内分泌、营养和代谢疾病
            "280-289.99",  # 血液和造血器官疾病
            "290-319.99",  # 精神疾病
            "320-389.99",  # 神经系统和感觉器官疾病
            "390-459.99",  # 循环系统疾病
            "460-519.99",  # 呼吸系统疾病
            "520-579.99",  # 消化系统疾病
            "580-629.99",  # 泌尿生殖系统疾病
            "630-679.99",  # 妊娠、分娩和产褥期并发症
            "680-709.99",  # 皮肤和皮下组织疾病
            "710-739.99",  # 肌肉骨骼系统和结缔组织疾病
            "740-759.99",  # 先天异常
            "760-779.99",  # 围产期疾患
            "780-799.99",  # 症状、体征和不明情况
            "800-999.99",  # 损伤和中毒
            "V01-V91.99",  # 补充分类
            "E000-E999.99" # 外因分类
        ]
        
        for code_range in code_ranges:
            try:
                descendants = icd9cm.get_descendants(code_range)
                all_codes.extend(descendants)
                print(f"从范围 {code_range} 获取到 {len(descendants)} 个代码")
            except Exception as e:
                print(f"处理范围 {code_range} 时出错: {e}")
                continue
    
    # 去重
    all_codes = list(set(all_codes))
    print(f"总共获取到 {len(all_codes)} 个唯一的 ICD9CM 代码")
    
    if not all_codes:
        print("未能获取到任何 ICD9CM 代码，请检查网络连接或 pyhealth 版本")
        return
    
    # 4. 开始映射
    print("开始映射 ICD9CM 到 CCSCM...")
    mapping_results = []
    all_ccscm_codes = set()  # 用于收集所有 CCSCM 编码
    
    # 分批处理以显示进度
    batch_size = 1000
    total_batches = (len(all_codes) + batch_size - 1) // batch_size
    
    for i in range(0, len(all_codes), batch_size):
        batch = all_codes[i:i + batch_size]
        batch_num = i // batch_size + 1
        
        print(f"处理批次 {batch_num}/{total_batches} (代码数量: {len(batch)})")
        
        for code in batch:
            try:
                # 获取代码描述
                description = icd9cm.lookup(code)
                
                # 映射到 CCSCM
                ccs_codes = icd9_to_ccs.map(code)
                
                # 收集 CCSCM 编码（去重去空值）
                for ccs_code in ccs_codes:
                    if ccs_code and ccs_code.strip():  # 去空值
                        all_ccscm_codes.add(ccs_code.strip())
                
                # 处理映射结果
                if ccs_codes:
                    ccs_codes_str = "; ".join(ccs_codes)
                else:
                    ccs_codes_str = "N/A"
                
                mapping_results.append({
                    "ICD9CM_Code": code,
                    "ICD9CM_Description": description,
                    "CCSCM_Codes": ccs_codes_str,
                    "Mapping_Count": len(ccs_codes) if ccs_codes else 0
                })
            except Exception as e:
                print(f"处理代码 {code} 时出错: {e}")
                mapping_results.append({
                    "ICD9CM_Code": code,
                    "ICD9CM_Description": "Error retrieving description",
                    "CCSCM_Codes": "ERROR",
                    "Mapping_Count": 0
                })
    
    # 5. 保存完整的映射结果到 CSV
    print("正在保存完整映射结果到 CSV...")
    df = pd.DataFrame(mapping_results)
    
    # 按 ICD9CM 代码排序
    df = df.sort_values("ICD9CM_Code").reset_index(drop=True)
    
    # 保存完整映射文件
    complete_filename = "icd9cm_to_ccscm_complete_mapping.csv"
    df.to_csv(complete_filename, index=False, encoding='utf-8')
    
    # 6. 保存去重后的所有 CCSCM 编码到单独文件
    print("正在保存所有去重的 CCSCM 编码...")
    # 转换为排序列表
    unique_ccscm_codes = sorted(list(all_ccscm_codes))
    
    # 创建 CCSCM 编码 DataFrame
    ccscm_df = pd.DataFrame({
        "CCSCM_Code": unique_ccscm_codes
    })
    
    # 保存 CCSCM 编码文件
    ccscm_filename = "unique_ccscm_codes.csv"
    ccscm_df.to_csv(ccscm_filename, index=False, encoding='utf-8')
    
    # 7. 生成统计信息
    total_codes = len(df)
    mapped_codes = len(df[df['Mapping_Count'] > 0])
    unmapped_codes = len(df[df['Mapping_Count'] == 0])
    unique_ccscm_count = len(unique_ccscm_codes)
    
    print(f"\n=== 映射完成 ===")
    print(f"总 ICD9CM 代码数: {total_codes}")
    print(f"成功映射: {mapped_codes} ({mapped_codes/total_codes*100:.2f}%)")
    print(f"未映射: {unmapped_codes} ({unmapped_codes/total_codes*100:.2f}%)")
    print(f"唯一 CCSCM 编码数: {unique_ccscm_count}")
    print(f"完整映射结果已保存到: {complete_filename}")
    print(f"唯一 CCSCM 编码已保存到: {ccscm_filename}")
    
    # 显示前几行示例
    print("\n=== 完整映射前5行示例 ===")
    print(df.head().to_string(index=False))
    
    print("\n=== 唯一 CCSCM 编码前10个示例 ===")
    print("\n".join(unique_ccscm_codes[:10]))
    
    return df, ccscm_df

# 执行映射
if __name__ == "__main__":
    try:
        result_df, ccscm_df = get_all_icd9cm_to_ccscm_mapping()
    except Exception as e:
        print(f"执行过程中发生错误: {e}")
        print("请确保:")
        print("1. 已安装最新版 pyhealth: pip install --upgrade pyhealth")
        print("2. 网络连接正常")
        print("3. 如果仍有问题，可以尝试手动指定 ICD9CM 代码列表")