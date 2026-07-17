# build_prescription_tables.py

import argparse
import sys
import os
import pandas as pd
from typing import List, Dict, Tuple, Set
import sqlite3
import json
import ast

# 添加路径以便导入项目模块
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 从您的项目中导入数据加载函数
from preprocess.data_load import preprocess_data

def extract_last_element(data):
    """
    提取列表中的最后一个元素
    如果是嵌套列表，提取最后一个子列表的最后一个元素
    """
    if not data:
        return None
    
    if isinstance(data, list):
        if len(data) == 0:
            return None
        last_item = data[-1]
        
        # 如果最后一个元素还是列表，继续提取最后一个
        if isinstance(last_item, list):
            return extract_last_element(last_item)
        else:
            return last_item
    else:
        return data

def extract_last_sublist(data):
    """
    提取嵌套列表中的最后一个子列表
    """
    if not data:
        return []
    
    if isinstance(data, list):
        if len(data) == 0:
            return []
        last_item = data[-1]
        
        # 如果最后一个元素是列表，返回它
        if isinstance(last_item, list):
            return last_item
        else:
            return [last_item]
    else:
        return [data]

def build_prescription_tables(dataset: List, output_prefix: str = 'prescription_data'):
    """
    构建处方相关的关系表
    根据新的数据结构要求：
    1. 使用visit_id作为处方号
    2. conditions和procedures是二级嵌套列表，只取最后一个子列表
    3. drugs是一级列表，直接使用
    4. weight, age, gender, HADM_time等一级列表只取最后一个值
    5. 生成四个CSV文件和一个SQLite数据库
    """
    print(f"开始处理 {len(dataset)} 位病人的数据...")
    
    # 初始化四个数据表
    prescription_disease_data = []    # 处方-疾病关系
    prescription_medication_data = [] # 处方-药物关系  
    prescription_procedure_data = []  # 处方-手术关系
    prescription_info_data = []       # 处方基本信息（汇总表）
    
    # 统计信息
    stats = {
        'total_patients': len(dataset),
        'patients_with_visits': 0,
        'total_prescriptions': 0,
        'unique_diseases': set(),
        'unique_drugs': set(),
        'unique_procedures': set()
    }
    
    for patient_idx, patient in enumerate(dataset):
        patient_id = patient.get('patient_id', '')
        visit_id = patient.get('visit_id', '')
        
        # 检查必要字段
        if not patient_id or not visit_id:
            continue
            
        stats['patients_with_visits'] += 1
        stats['total_prescriptions'] += 1
        
        # 提取数据（只取最后一个值）
        weight = extract_last_element(patient.get('weight', []))
        age = extract_last_element(patient.get('age', []))
        gender = extract_last_element(patient.get('gender', []))
        hadm_time = extract_last_element(patient.get('HADM_time', []))
        birth_datetime = patient.get('patient.birth_datetime', '')  # 直接取值，不是列表
        
        # 提取conditions的最后一个子列表
        conditions_raw = patient.get('conditions', [])
        conditions = extract_last_sublist(conditions_raw)
        
        # 提取procedures的最后一个子列表  
        procedures_raw = patient.get('procedures', [])
        procedures = extract_last_sublist(procedures_raw)
        
        # drugs是一级列表，直接使用
        drugs = patient.get('drugs', [])
        
        # 确保drugs是列表格式
        if not isinstance(drugs, list):
            drugs = [drugs] if drugs else []
        
        # 更新统计信息
        stats['unique_diseases'].update(conditions)
        stats['unique_drugs'].update(drugs)
        stats['unique_procedures'].update(procedures)
        
        # 调试输出前几个病人的数据
        if patient_idx < 3:
            print(f"\n=== 病人 {patient_id} - 就诊 {visit_id} ===")
            print(f"体重: {weight}, 年龄: {age}, 性别: {gender}")
            print(f"就诊时间: {hadm_time}")
            print(f"出生日期: {birth_datetime}")
            print(f"疾病: {conditions} (数量: {len(conditions)})")
            print(f"药物: {drugs} (数量: {len(drugs)})")
            print(f"手术: {procedures} (数量: {len(procedures)})")
            print(f"原始conditions结构: {type(conditions_raw)}, 长度: {len(conditions_raw)}")
            print(f"原始drugs结构: {type(drugs)}, 长度: {len(drugs)}")
        
        # 创建处方基本信息（汇总表）
        prescription_info = {
            'prescription_id': visit_id,  # 使用visit_id作为处方号
            'patient_id': patient_id,
            'visit_id': visit_id,
            'weight': weight,
            'age': age,
            'gender': gender,
            'hadm_time': hadm_time,
            'birth_datetime': birth_datetime,
            'disease_count': len(conditions),
            'drug_count': len(drugs),
            'procedure_count': len(procedures)
        }
        prescription_info_data.append(prescription_info)
        
        # 处理处方-疾病关系
        for disease_code in conditions:
            if disease_code:  # 确保不是空值
                prescription_disease_data.append({
                    'prescription_id': visit_id,
                    'patient_id': patient_id,
                    'visit_id': visit_id,
                    'disease_code': str(disease_code).strip(),
                    'disease_type': 'diagnosis',
                    'weight': weight,
                    'age': age,
                    'gender': gender,
                    'hadm_time': hadm_time,
                    'birth_datetime': birth_datetime
                })
        
        # 处理处方-手术关系
        for procedure_code in procedures:
            if procedure_code:
                prescription_procedure_data.append({
                    'prescription_id': visit_id,
                    'patient_id': patient_id,
                    'visit_id': visit_id,
                    'procedure_code': str(procedure_code).strip(),
                    'procedure_type': 'procedure',
                    'weight': weight,
                    'age': age,
                    'gender': gender,
                    'hadm_time': hadm_time,
                    'birth_datetime': birth_datetime
                })
        
        # 处理处方-药物关系
        for drug_code in drugs:
            if drug_code:
                prescription_medication_data.append({
                    'prescription_id': visit_id,
                    'patient_id': patient_id,
                    'visit_id': visit_id,
                    'drug_code': str(drug_code).strip(),
                    'drug_type': 'medication',
                    'weight': weight,
                    'age': age,
                    'gender': gender,
                    'hadm_time': hadm_time,
                    'birth_datetime': birth_datetime
                })
        
        # 进度显示
        if (patient_idx + 1) % 1000 == 0:
            print(f"已处理 {patient_idx + 1} 位病人...")
    
    print(f"\n数据处理完成！")
    print(f"共生成 {len(prescription_info_data)} 个处方记录")
    
    # 打印统计信息
    print(f"\n=== 数据统计 ===")
    print(f"总病人数: {stats['total_patients']}")
    print(f"有就诊记录的病人数: {stats['patients_with_visits']}")
    print(f"总处方数: {stats['total_prescriptions']}")
    print(f"唯一疾病编码数量: {len(stats['unique_diseases'])}")
    print(f"唯一药物编码数量: {len(stats['unique_drugs'])}")
    print(f"唯一手术编码数量: {len(stats['unique_procedures'])}")
    
    # 保存为CSV文件
    save_to_csv(
        prescription_info_data,
        prescription_disease_data,
        prescription_medication_data,
        prescription_procedure_data,
        output_prefix
    )
    
    # 保存到SQLite数据库
    save_to_sqlite(
        prescription_info_data,
        prescription_disease_data,
        prescription_medication_data,
        prescription_procedure_data,
        f"{output_prefix}.db"
    )
    
    return prescription_info_data, prescription_disease_data, prescription_medication_data, prescription_procedure_data

def save_to_csv(info_data, disease_data, medication_data, procedure_data, output_prefix):
    """保存数据为四个CSV文件"""
    print("\n=== 保存为CSV文件 ===")
    
    # 1. 处方基本信息表
    df_info = pd.DataFrame(info_data)
    info_file = f'{output_prefix}_info.csv'
    df_info.to_csv(info_file, index=False, encoding='utf-8')
    print(f"处方基本信息保存到: {info_file} (记录数: {len(df_info)})")
    
    # 2. 处方-疾病关系表
    df_disease = pd.DataFrame(disease_data)
    disease_file = f'{output_prefix}_disease.csv'
    df_disease.to_csv(disease_file, index=False, encoding='utf-8')
    print(f"处方-疾病关系保存到: {disease_file} (记录数: {len(df_disease)})")
    
    # 3. 处方-药物关系表
    df_medication = pd.DataFrame(medication_data)
    medication_file = f'{output_prefix}_medication.csv'
    df_medication.to_csv(medication_file, index=False, encoding='utf-8')
    print(f"处方-药物关系保存到: {medication_file} (记录数: {len(df_medication)})")
    
    # 4. 处方-手术关系表
    df_procedure = pd.DataFrame(procedure_data)
    procedure_file = f'{output_prefix}_procedure.csv'
    df_procedure.to_csv(procedure_file, index=False, encoding='utf-8')
    print(f"处方-手术关系保存到: {procedure_file} (记录数: {len(df_procedure)})")
    
    # 显示数据样例
    print(f"\n数据样例:")
    print("处方基本信息前3行:")
    print(df_info.head(3))
    print(f"\n处方-疾病关系前3行:")
    print(df_disease.head(3))
    print(f"\n处方-药物关系前3行:")
    print(df_medication.head(3))
    print(f"\n处方-手术关系前3行:")
    print(df_procedure.head(3))

def save_to_sqlite(info_data, disease_data, medication_data, procedure_data, output_file):
    """保存数据到SQLite数据库"""
    print(f"\n=== 保存到SQLite数据库: {output_file} ===")
    
    conn = sqlite3.connect(output_file)
    
    # 创建四个表
    pd.DataFrame(info_data).to_sql('prescription_info', conn, if_exists='replace', index=False)
    pd.DataFrame(disease_data).to_sql('prescription_disease', conn, if_exists='replace', index=False)
    pd.DataFrame(medication_data).to_sql('prescription_medication', conn, if_exists='replace', index=False)
    pd.DataFrame(procedure_data).to_sql('prescription_procedure', conn, if_exists='replace', index=False)
    
    # 验证数据
    print("\n=== 验证数据库数据 ===")
    
    # 检查处方基本信息
    df_info = pd.read_sql("SELECT * FROM prescription_info LIMIT 5", conn)
    print("处方基本信息样例:")
    print(df_info[['prescription_id', 'patient_id', 'visit_id', 'disease_count', 'drug_count', 'procedure_count']])
    
    # 检查药物关系
    df_med = pd.read_sql("""
        SELECT pm.prescription_id, pm.patient_id, pm.visit_id, pm.drug_code, pi.drug_count
        FROM prescription_medication pm
        JOIN prescription_info pi ON pm.prescription_id = pi.prescription_id
        WHERE pm.prescription_id IN (SELECT prescription_id FROM prescription_info LIMIT 5)
        ORDER BY pm.prescription_id, pm.drug_code
    """, conn)
    print("\n前5个处方的药物关系:")
    print(df_med)
    
    # 检查每个处方的药物数量统计
    df_prescription_drugs = pd.read_sql("""
        SELECT prescription_id, patient_id, visit_id, COUNT(*) as actual_drug_count
        FROM prescription_medication 
        GROUP BY prescription_id, patient_id, visit_id
        ORDER BY prescription_id
        LIMIT 10
    """, conn)
    print("\n前10个处方的实际药物数量:")
    print(df_prescription_drugs)
    
    # 检查药物数量分布
    df_drug_count_stats = pd.read_sql("""
        SELECT drug_count, COUNT(*) as prescription_count
        FROM prescription_info
        GROUP BY drug_count
        ORDER BY drug_count DESC
        LIMIT 20
    """, conn)
    print("\n药物数量分布 (前20种):")
    print(df_drug_count_stats)
    
    # 验证表记录数
    tables = ['prescription_info', 'prescription_disease', 'prescription_medication', 'prescription_procedure']
    for table in tables:
        count = pd.read_sql(f"SELECT COUNT(*) as count FROM {table}", conn).iloc[0]['count']
        print(f"{table} 表记录数: {count}")
    
    conn.close()
    print(f"SQLite数据库保存完成: {output_file}")

def analyze_dataset_structure(dataset, sample_size=3):
    """分析数据集结构"""
    print(f"\n=== 分析数据集结构（采样 {sample_size} 个病人）===")
    
    for i in range(min(sample_size, len(dataset))):
        patient = dataset[i]
        print(f"\n--- 病人 {i} ---")
        print(f"病人ID: {patient.get('patient_id', 'N/A')}")
        print(f"就诊ID: {patient.get('visit_id', 'N/A')}")
        
        # 分析关键字段
        for key in ['conditions', 'drugs', 'procedures', 'weight', 'age', 'gender', 'HADM_time', 'patient.birth_datetime']:
            if key in patient:
                value = patient[key]
                print(f"{key}:")
                print(f"  类型: {type(value)}")
                if isinstance(value, list):
                    print(f"  长度: {len(value)}")
                    if len(value) > 0:
                        print(f"  第一个元素: {value[0]} (类型: {type(value[0])})")
                        print(f"  最后一个元素: {value[-1]} (类型: {type(value[-1])})")
                        
                        # 如果是嵌套列表，分析嵌套结构
                        if isinstance(value[0], list):
                            print(f"  嵌套长度: {len(value[0])}")
                            if len(value[0]) > 0:
                                print(f"  嵌套第一个元素: {value[0][0]}")
                                print(f"  嵌套最后一个元素: {value[0][-1]}")
                else:
                    print(f"  值: {value}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description="构建处方相关的关系表")
    parser.add_argument('--dataset', type=str, default="mimic3", choices=['mimic3', 'mimic4'],
                        help='要使用的数据集')
    parser.add_argument('--output', type=str, default='prescription_data',
                        help='输出文件前缀（用于CSV和数据库）')
    parser.add_argument('--analyze-only', action='store_true',
                        help='只分析数据结构，不保存文件')
    parser.add_argument('--developer', action='store_true', 
                help='激活开发者模式')
    
    args = parser.parse_args()
    
    print("开始加载数据集...")
    dataset = preprocess_data(args, task="drug_rec_ts")
    print(f"数据集加载完成，共 {len(dataset)} 位病人")
    
    # 分析数据结构
    analyze_dataset_structure(dataset, sample_size=5)
    
    if not args.analyze_only:
        # 构建处方表
        info_data, disease_data, medication_data, procedure_data = build_prescription_tables(
            dataset, args.output
        )
        
        print(f"\n=== 任务完成 ===")
        print(f"CSV文件前缀: {args.output}")
        print(f"数据库文件: {args.output}.db")
        print(f"处方基本信息: {len(info_data)} 条记录")
        print(f"处方-疾病关系: {len(disease_data)} 条记录")
        print(f"处方-药物关系: {len(medication_data)} 条记录")
        print(f"处方-手术关系: {len(procedure_data)} 条记录")
    else:
        print("数据分析完成（未保存文件）")

if __name__ == '__main__':
    main()