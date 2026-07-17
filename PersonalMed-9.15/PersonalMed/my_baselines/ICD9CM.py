from pyhealth.medcode import InnerMap
import pandas as pd

# 1. 加载 ICD9CM 字典
icd9cm = InnerMap.load("ICD9CM")

# 2. 查看对象实际可用的方法
print("ICD9CM 实际方法:", [m for m in dir(icd9cm) if not m.startswith('__')])
# 输出示例: ['available_attributes', 'convert', 'get_ancestors', 'get_descendants', 'graph', 'lookup', ...]

# 3. 获取单个代码的描述（确认基础功能正常）
code = "428.0"
print(f"{code}: {icd9cm.lookup(code)}")  # 正常输出描述

# 4. 获取完整字典（改用 get_descendants）
def get_full_icd9cm_dict():
    """获取完整的 ICD9CM 字典（代码 -> 描述）"""
    full_dict = {}
    
    # 方法1：尝试从已知的根节点开始（ICD9CM的常见根节点）
    root_candidates = [
        "001-999.99",  # 完整代码范围
        "001-139.99",  # 传染病
        "140-239.99",  # 肿瘤
        "390-459.99",  # 循环系统疾病（包含428.0）
    ]
    
    for root in root_candidates:
        try:
            # 获取该根节点下的所有后代代码
            codes = icd9cm.get_descendants(root)
            for code in codes:
                full_dict[code] = icd9cm.lookup(code)
            break  # 找到有效根节点后退出
        except Exception as e:
            print(f"尝试根节点 {root} 失败: {e}")
            continue
    
    # 方法2：如果找不到根节点，尝试遍历所有已知代码范围
    if not full_dict:
        code_ranges = [
            (f"{i:03d}-{i+99:03d}.99" for i in range(1, 900, 100)),  # 主分类
            ["V01-V91.99", "E000-E999.99"]  # 补充分类
        ]
        for code_range in code_ranges:
            try:
                codes = icd9cm.get_descendants(code_range)
                for code in codes:
                    full_dict[code] = icd9cm.lookup(code)
            except:
                continue
    
    return full_dict

# 获取字典
icd9cm_dict = get_full_icd9cm_dict()
print(f"获取到 {len(icd9cm_dict)} 个ICD9CM代码")

# 5. 保存到CSV
if icd9cm_dict:
    pd.DataFrame(icd9cm_dict.items(), columns=["code", "description"])\
      .to_csv("icd9cm_full_dictionary.csv", index=False)
    print("已保存到 icd9cm_full_dictionary.csv")
else:
    print("未能获取字典，请检查：")
    print("1. 是否安装最新版pyhealth: pip install --upgrade pyhealth")
    print("2. 网络是否可访问: ping google.com")
    print("3. 尝试更换根节点: 修改root_candidates列表")