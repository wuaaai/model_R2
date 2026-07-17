import torch.nn as nn
import dill
import sys
import os
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
print(sys.path)
import OverWrite_mimic3
def load_preprocessed_data(filepath):
    data = dill.load(open(filepath, 'rb'))
    print(f"Data loaded from {filepath}")
    return data

#data[visit_id,patient_id,conditions,proceduers,drugs,drugs_hist,lab_item,lab_flag,inj_amt,inj_item,weight,age,gender,HADM_time,patient_birth_datetime]
if __name__ == "__main__":
    data_path = '/home/workstation/guanY/PersonalMed-9.15/PersonalMed/data/mimic3/processed_data/drug_rec/processed_data.pkl'
    data = load_preprocessed_data(data_path)
    print(type(data))                  # 查看对象类型
    print(dir(data))                   # 查看对象所有属性和方法
    print(data.available_keys)         # 确认支持的字段名
    share_features = ['visit_id','patient_id','lab_item','lab_flag','inj_amt','inj_item','weight','age,gender','HADM_time','patient_birth_datetime']
    organ_features = ['conditions','proceduers']
    
    print(share_features)
    

