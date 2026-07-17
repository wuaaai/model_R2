import json
import ast
import re
from datetime import datetime


def parse_custom_format(file_path):
    """
    解析自定义格式的医疗数据文本文件
    返回包含所有样本的字典列表
    """
    samples = []

    # 定义正则表达式匹配样本格式
    pattern = re.compile(r'样本 (\d+): (.*)')

    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue

            # 匹配样本编号和数据部分
            match = pattern.match(line)
            if not match:
                print(f"格式错误，跳过行: {line}")
                continue

            sample_num, data_str = match.groups()

            try:
                # 数据预处理
                data_str = data_str.replace("'", '"')  # 替换单引号为双引号
                data_str = re.sub(r'\bnan\b', 'null', data_str)  # 处理nan值
                data_str = re.sub(r'\bNone\b', 'null', data_str)  # 处理None值

                # 将字符串转换为字典
                data_dict = ast.literal_eval(data_str)

                # 转换日期格式
                if 'patient.birth_datetime' in data_dict:
                    data_dict['patient_birth_datetime'] = data_dict.pop('patient.birth_datetime')
                if 'HADM_time' in data_dict:
                    data_dict['HADM_time'] = [datetime.strptime(t, "%Y-%m-%d %H:%M:%S").isoformat()
                                              for t in data_dict['HADM_time']]

                samples.append({
                    "sample_number": int(sample_num),
                    "data": data_dict
                })

            except (SyntaxError, ValueError, TypeError) as e:
                print(f"解析样本 {sample_num} 失败: {str(e)}")
                continue

    return samples


def save_pretty_json(data, output_file):
    """
    保存格式化的JSON文件，特别处理长列表
    """

    class CustomEncoder(json.JSONEncoder):
        def encode(self, obj):
            # 处理长列表的格式化
            if isinstance(obj, list):
                if len(obj) > 10:  # 超过10个元素换行显示
                    return '[\n' + ',\n'.join(self.encode(item) for item in obj) + '\n]'
                else:
                    return '[' + ', '.join(self.encode(item) for item in obj) + ']'
            return super().encode(obj)

    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, cls=CustomEncoder)


if __name__ == "__main__":
    input_file = "10.txt"  # 你的输入文件路径
    output_file = "formatted_data.json"  # 输出文件路径

    # 解析数据
    samples = parse_custom_format(input_file)

    # 保存格式化后的JSON
    save_pretty_json(samples, output_file)

    print(f"成功转换 {len(samples)} 个样本到 {output_file}")