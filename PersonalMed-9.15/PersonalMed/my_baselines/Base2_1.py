import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn
from pyhealth.medcode import InnerMap
from torch.nn.utils.rnn import unpack_sequence
from collections import Counter
from .MOE import *
from .expert_select import CCSCM_ExpertSelector

def aggregate_tensors(tensors, device):
    """
    将多个张量聚合到最大长度
    :param tensors: list of tensors
    :return: 聚合后的张量, 每个batch的长度
    """
    max_len = max([x.size(1) for x in tensors])
    padded_inputs = []
    lengths = []
 
    for x in tensors:
        lengths.append(x.size(0))
        padding = torch.zeros(x.size(0), max_len - x.size(1), x.size(2)).to(device)
        padded_x = torch.cat((x, padding), dim=1)
        padded_inputs.append(padded_x)

    aggregated_tensor = torch.cat(padded_inputs, dim=0)
    return aggregated_tensor, lengths


def split_tensor(tensor, lengths, max_len):
    """
    将聚合的张量拆分为原始形状
    :param tensor: 聚合的张量
    :param lengths: 每个batch的长度
    :param max_len: 最大长度
    :return: 拆分后的张量列表
    """
    index = 0
    outputs = []

    for length in lengths:
        output_tensor = tensor[index:index + length]
        outputs.append(output_tensor)
        index += length

    outputs = [x[:, :max_len, :] for x in outputs]
    return outputs


def extract_and_transpose(tensor_list):
    """
    提取每个张量的最后一个序列并转置
    :param tensor_list: list of tensors
    :return: 处理后的张量列表
    """
    processed_tensors = []
    for tensor in tensor_list:
        last_seq = tensor[:, -1:, :]  # 提取最后一个序列
        transposed_seq = last_seq.transpose(0, 1)  # 转置
        processed_tensors.append(transposed_seq)
    return processed_tensors

# 索引--->ICD编码   获取病人的所有疾病和手术ICD编码
def decode_icd_sequence(self, batch_data, feature_key="condition"):
    """
    解码指定 feature_key（如 "condition"）的 ICD 索引为原始编码。

    :param batch_data: 输入的batch数据
    :param feature_key: 要解码的特征名，如 "condition"
    :return: list[list[list[str]]], 形状为 [病人][visit][ICD编码]
    """
    tokenizer = self.visit_event_token[feature_key]
    decoded_batch = []

    for patient_visits in batch_data[feature_key]:  # 每个病人的多次就诊
        decoded_patient = []
        for visit in patient_visits:  # 每次就诊
            # 索引解码成ICD编码
            icd_codes = [tokenizer.decode(idx) for idx in visit if idx != tokenizer.get_padding_index()]
            decoded_patient.append(icd_codes)
        decoded_batch.append(decoded_patient)

    return decoded_batch

def assign_domain_expert(icd_codes):
    """
    根据一个病人所有ICD-9编码分配领域专家编号。
    :param icd_codes: List[str] 病人所有ICD-9编码（可能带小数点）
    :return: int 领域专家编号（0-18）
    """

    def map_icd_to_expert(icd):
        """
        将单个ICD编码映射到专家编号。
        这里只是示例规则，可根据你的项目进行精细调整。
        """
        icd = icd.replace('.', '')  # 去掉小数点
        if icd.startswith('001') or icd.startswith('139'):
            return 0  # 感染病
        elif icd.startswith('250'):
            return 1  # 糖尿病/内分泌
        elif icd.startswith('390') or icd.startswith('459'):
            return 2  # 循环系统疾病
        elif icd.startswith('460') or icd.startswith('519'):
            return 3  # 呼吸系统
        elif icd.startswith('520') or icd.startswith('579'):
            return 4  # 消化系统
        elif icd.startswith('580') or icd.startswith('629'):
            return 5  # 泌尿生殖系统
        elif icd.startswith('710') or icd.startswith('739'):
            return 6  # 肌肉骨骼系统
        elif icd.startswith('780') or icd.startswith('799'):
            return 7  # 非特异症状
        elif icd.startswith('800') or icd.startswith('999'):
            return 8  # 创伤/中毒
        elif icd.startswith('V'):
            return 9  # V编码：辅助性情况
        elif icd.startswith('E'):
            return 10  # 外部原因
        elif icd.startswith('996') or icd.startswith('999'):
            return 11  # 手术后并发症
        elif icd.startswith('37') or icd.startswith('36'):
            return 12  # 心脏手术
        elif icd.startswith('96') or icd.startswith('97'):
            return 13  # 呼吸支持/监护
        elif icd.startswith('99'):
            return 14  # 药物治疗或注射
        elif icd.startswith('401') or icd.startswith('405'):
            return 15  # 高血压
        elif icd.startswith('280') or icd.startswith('289'):
            return 16  # 血液病
        elif icd.startswith('290') or icd.startswith('319'):
            return 17  # 精神病/神经系统
        else:
            return 18  # 其他未知

    # 映射所有编码到专家编号
    expert_list = [map_icd_to_expert(code) for code in icd_codes]

    # 统计每类专家编号的数量
    counter = Counter(expert_list)

    # 返回出现最多的专家编号（tie时取编号最小者）
    most_common_expert = counter.most_common(1)[0][0]
    return most_common_expert


class Multi_DT(nn.Module):
    def __init__(
            self,
            Tokenizers_visit_event,
            Tokenizers_monitor_event,
            output_size,
            device,
            embedding_dim,
            dropout,
            task,  # 新增：支持多任务
            use_moe
    ):
        super(Multi_DT, self).__init__()
        self.embedding_dim = embedding_dim
        self.device = device
        self.dropout = torch.nn.Dropout(p=dropout)
        self.use_moe = use_moe

        # 新增：判断任务类型，支持多任务
        self.multi_task = (task == "multi_task")
        self.num_tasks = 2 if self.multi_task else 1

        # 根据是否多任务分别处理 tokenizer 和 label_size
        if self.multi_task:
            # Tokenizers_visit_event, Tokenizers_monitor_event 传入时为 (tokenizer_task0, tokenizer_task1)
            self.visit_event_token = Tokenizers_visit_event  # list/tuple of 2 dicts
            self.monitor_event_token = Tokenizers_monitor_event  # list/tuple of 2 dicts
            self.output_size = output_size  # list/tuple of 2 ints
        else:
            # 单任务时，为了统一后续代码，把单个 tokenizer 包成 list
            self.visit_event_token = [Tokenizers_visit_event]  # wrap in list for uniform handling
            self.monitor_event_token = [Tokenizers_monitor_event]
            # 输出尺寸也以 list 形式保存，方便传给 MoE
            self.output_size = [output_size]

        # 初始化专家选择器
        self.selector = CCSCM_ExpertSelector(num_experts=19, embedding_dim=64)

        # embeddings: 使用统一 key "task{t}_{feature_key}"
        self.embeddings = nn.ModuleDict()
        # 为每种event（包含monitor和visit）添加一种嵌入
        for t in range(self.num_tasks):
            for feature_key in self.visit_event_token[t].keys():
                tokenizer = self.visit_event_token[t][feature_key]
                # MODIFIED: 统一 embedding key 名称，便于 forward 中索引
                self.embeddings[f"task{t}_{feature_key}"] = nn.Embedding(
                    tokenizer.get_vocabulary_size(),
                    self.embedding_dim,
                    padding_idx=tokenizer.get_padding_index(),
                )
            # 注释掉monitor相关的嵌入
            # for feature_key in self.monitor_event_token[t].keys():
            #     tokenizer = self.monitor_event_token[t][feature_key]
            #     # MODIFIED: 统一 embedding key 名称，便于 forward 中索引
            #     self.embeddings[f"task{t}_{feature_key}"] = nn.Embedding(
            #         tokenizer.get_vocabulary_size(),
            #         self.embedding_dim,
            #         padding_idx=tokenizer.get_padding_index(),
            #     )

        # visit_gru: 使用与 embeddings 相同的 key 规则 "task{t}_{feature_key}"
        self.visit_gru = nn.ModuleDict()
        # 为每种visit_event添加一种gru
        for t in range(self.num_tasks):
            for feature_key in self.visit_event_token[t].keys():
                # MODIFIED: key 与 embeddings 保持一致
                self.visit_gru[f"task{t}_{feature_key}"] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)
            # 注释掉monitor相关的GRU
            # for feature_key in self.monitor_event_token[t].keys():
            #     self.visit_gru[f"task{t}_{feature_key}"] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)
            for feature_key in ['weight', 'age']:
                self.visit_gru[f"task{t}_{feature_key}"] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

        # monitor_gru: 同样使用 task-prefixed keys
        self.monitor_gru = nn.ModuleDict()
        # 为每种monitor_event添加一种gru
        # 注释掉monitor_gru的初始化
        # for t in range(self.num_tasks):
        #     for feature_key in self.monitor_event_token[t].keys():
        #         self.monitor_gru[f"task{t}_{feature_key}"] = torch.nn.GRU(self.embedding_dim, self.embedding_dim, batch_first=True)

        self.fc_age = nn.Linear(1, self.embedding_dim)
        self.fc_weight = nn.Linear(1, self.embedding_dim)
        # self.fc_inj_amt = nn.Linear(1, self.embedding_dim)

        # 修改item_num：去掉monitor相关的特征数量
        item_num = len(self.visit_event_token[0].keys()) + 2  # visit events + age + weight
        # self.fc_patient = nn.Sequential(
        #     torch.nn.ReLU(),
        #     nn.Linear(item_num * self.embedding_dim, output_size)
        # )

        # MODIFIED: 传入 output_dims 列表（兼容单任务和多任务）
        if self.use_moe:
            self.fc_patient = MoE(
                input_dim=item_num * self.embedding_dim,
                output_dims=self.output_size,  # 始终传 list，兼容单/多任务
                num_domains=19,
                num_tasks=self.num_tasks,
                hidden_dim=128
            )
        else:
            # 消融：不用 MoE，直接线性层
            if self.multi_task:
                self.fc_patient = nn.ModuleList([
                    nn.Sequential(
                        nn.ReLU(),
                        nn.Linear(item_num * self.embedding_dim, self.output_size[i])
                    )
                    for i in range(self.num_tasks)
                ])
            else:
                self.fc_patient = nn.Sequential(
                    nn.ReLU(),
                    nn.Linear(item_num * self.embedding_dim, self.output_size[0])
                )
        

        # MODIFIED: 为兼容旧代码，初始化两个属性供可能的旧处引用（但 forward 中我们按 task_idx 使用 tokenizer）
        # feature_visit_event_keys 和 feature_monitor_event_keys 保存 task0 的特征键列表（常用默认）
        self.feature_visit_event_keys = list(self.visit_event_token[0].keys())
        self.feature_monitor_event_keys = list(self.monitor_event_token[0].keys())


    # 直接返回原始ICD编码的结构
    def extract_icd_sequence(self, batch_data, feature_key):
        """
        提取指定 feature_key（如 "conditions"）的 ICD 编码序列。

        :param batch_data: 输入的batch数据
        :param feature_key: 要提取的特征名，如 "conditions"
        :return: list[list[list[str]]], 形状为 [病人][visit][ICD编码]
        """
        return batch_data[feature_key]
    
    def assign_domain_expert(icd_codes):
        """
        根据病人所有 ICD-9 编码（诊断或手术）分配领域专家编号（0-18）。

        :param icd_codes: List[str]，病人所有 ICD-9 编码，原始字符串格式
        :return: int，分配的专家编号
        """

        def map_icd_to_expert(icd):
            icd = icd.replace('.', '')  # 去掉小数点，统一格式

            # ICD-9-CM 诊断编码（001-999, Vxx, Exx）
            if icd.startswith('V'):
                return 10  # V 编码：社会因素、辅助性条件
            if icd.startswith('E'):
                return 11  # E 编码：外部原因

            try:
                icd_num = int(icd)
            except ValueError:
                return 18  # 不合法编码，归为"其他"

            # ----------------- 以下是 ICD-9-CM 分类逻辑 -----------------
            if 1 <= icd_num <= 139:
                return 0  # 传染病与寄生虫病
            elif 140 <= icd_num <= 239:
                return 1  # 肿瘤
            elif 240 <= icd_num <= 279:
                return 2  # 内分泌、营养及代谢疾病，免疫性疾病
            elif 280 <= icd_num <= 289:
                return 3  # 血液及造血器官疾病
            elif 290 <= icd_num <= 319:
                return 4  # 精神障碍
            elif 320 <= icd_num <= 389:
                return 5  # 神经系统与感觉器官疾病
            elif 390 <= icd_num <= 459:
                return 6  # 循环系统疾病
            elif 460 <= icd_num <= 519:
                return 7  # 呼吸系统疾病
            elif 520 <= icd_num <= 579:
                return 8  # 消化系统疾病
            elif 580 <= icd_num <= 629:
                return 9  # 泌尿生殖系统疾病
            elif 630 <= icd_num <= 679:
                return 12  # 妇产科疾病
            elif 680 <= icd_num <= 709:
                return 13  # 皮肤与结缔组织疾病
            elif 710 <= icd_num <= 739:
                return 14  # 骨骼肌肉系统和结缔组织疾病
            elif 740 <= icd_num <= 759:
                return 15  # 先天异常
            elif 760 <= icd_num <= 779:
                return 16  # 围产期疾病
            elif 780 <= icd_num <= 799:
                return 17  # 体征、症状和不明原因疾病
            elif 800 <= icd_num <= 999:
                return 18  # 创伤与中毒
            else:
                return 18  # 其他未知或超范围

        # ------------------ 统计所有编码对应的专家编号 ------------------
        expert_list = [map_icd_to_expert(code) for code in icd_codes]
        counter = Counter(expert_list)

        # 返回出现次数最多的专家编号（若 tie，取最小者）
        most_common_expert = counter.most_common(1)[0][0]
        return most_common_expert
    
    def forward(self, batch_data, task=None):
        """
        :param batch_data: 输入批次数据
        :param task: 任务名称，"drug" 或 "diag"，多任务模式必传
        :return: 对应任务的logits张量
        """

        # MODIFIED: 处理多任务与单任务的 task 索引映射
        if self.multi_task:
            if task is None:
                raise ValueError("Multi-task mode requires 'task' argument in forward")
            # 允许 task 传入 "drug" 或 "diag"（训练脚本中你传 "drug"/"diag"）
            task_map = {'drug': 0, 'diag': 1}
            if task not in task_map:
                raise ValueError(f"Unknown task '{task}' for multi-task model")
            task_idx = task_map[task]
            task_prefix = f"task{task_idx}"
        else:
            # 单任务模式，不用传task，直接取0索引
            task_idx = 0
            task_prefix = f"task{task_idx}" if self.num_tasks == 1 else ""

        batch_size = len(batch_data['visit_id'])
        patient_emb_list = []

        """处理 lab, inj 等监控事件"""
        # 注释掉所有monitor相关的处理代码
        # MODIFIED: 以实际传入的 task_idx 的 monitor_tokenizer keys 为准
        # monitor_keys = list(self.monitor_event_token[task_idx].keys())
        # # 将monitor keys 两两配对 (原你代码的 feature_paris)
        # feature_pairs = list(zip(*[iter(monitor_keys)] * 2))
        # for feature_key1, feature_key2 in feature_pairs:
        #     monitor_emb_list = []
        #     for patient in range(batch_size):
        #         x1 = self.monitor_event_token[task_idx][feature_key1].batch_encode_3d(
        #             batch_data[feature_key1][patient], max_length=(400, 1024)
        #         )
        #         x1 = torch.tensor(x1, dtype=torch.long, device=self.device)
        #         x2 = self.monitor_event_token[task_idx][feature_key2].batch_encode_3d(
        #             batch_data[feature_key2][patient], max_length=(400, 1024)
        #         )
        #         x2 = torch.tensor(x2, dtype=torch.long, device=self.device)

        #         # 修改：支持多任务，embedding key 加上 task 前缀（与 __init__ 一致）
        #         embed_key1 = f"task{task_idx}_{feature_key1}"
        #         embed_key2 = f"task{task_idx}_{feature_key2}"
        #         x1 = self.dropout(self.embeddings[embed_key1](x1))
        #         x2 = self.dropout(self.embeddings[embed_key2](x2))

        #         x = torch.mul(x1, x2)
        #         x = torch.sum(x, dim=2)
        #         monitor_emb_list.append(x)

        #     aggregated_monitor_tensor, lengths = aggregate_tensors(monitor_emb_list, self.device)

        #     # 修改：支持多任务，monitor_gru key 加上 task 前缀
        #     gru_key = f"task{task_idx}_{feature_key1}"
        #     output, hidden = self.monitor_gru[gru_key](aggregated_monitor_tensor)

        #     max_len = max([x.size(1) for x in monitor_emb_list])
        #     split_outputs = split_tensor(output, lengths, max_len)
        #     visit_emb_list = extract_and_transpose(split_outputs)
        #     aggregated_visit_tensor, lengths = aggregate_tensors(visit_emb_list, self.device)

        #     # 修改：支持多任务，visit_gru key 加上 task 前缀
        #     output, hidden = self.visit_gru[gru_key](aggregated_visit_tensor)
        #     patient_emb_list.append(hidden.squeeze(dim=0))

        """处理条件、手术、药物等访问事件"""
        # MODIFIED: 以当前 task_idx 的 visit tokenizer keys 为准
        visit_keys = list(self.visit_event_token[task_idx].keys())
        for feature_key in visit_keys:
            x = self.visit_event_token[task_idx][feature_key].batch_encode_3d(batch_data[feature_key])
            x = torch.tensor(x, dtype=torch.long, device=self.device)

            # 修改：使用 task-prefixed embedding key
            embed_key = f"task{task_idx}_{feature_key}"
            x = self.dropout(self.embeddings[embed_key](x))

            x = torch.sum(x, dim=2)
            gru_key = embed_key
            output, hidden = self.visit_gru[gru_key](x)

            patient_emb_list.append(hidden.squeeze(dim=0))

        """处理weight和age特征"""
        for feature_key in ['weight', 'age']:
            x = batch_data[feature_key]
            max_length = max(len(sublist) for sublist in x)
            x = [[float(item) for item in sublist] + [0] * (max_length - len(sublist)) for sublist in x]
            x = torch.tensor(x, dtype=torch.float, device=self.device)

            num_patients, num_visits = x.shape
            x = x.view(-1, 1)
            mask = (x == 0)

            if feature_key == 'weight':
                x = self.dropout(self.fc_weight(x))
            elif feature_key == 'age':
                x = self.dropout(self.fc_age(x))

            x = x * (~mask)
            x = x.view(num_patients, num_visits, -1)

            # 修改：支持多任务，gru key加上 task 前缀
            gru_key = f"task{task_idx}_{feature_key}"
            output, hidden = self.visit_gru[gru_key](x)

            patient_emb_list.append(hidden.squeeze(dim=0))

        # 获取专家选择器输入（conditions）
        cond_icd = self.extract_icd_sequence(batch_data, feature_key="conditions")
        domain_expert_ids = []
        for patient_conditions in cond_icd:
            expert_id, _ = self.selector(patient_conditions)
            domain_expert_ids.append(expert_id)

        domain_expert_ids = torch.tensor(domain_expert_ids, dtype=torch.long, device=self.device)
        patient_emb = torch.cat(patient_emb_list, dim=-1)
        if self.use_moe:
            # 修改：支持多任务，传入当前 task_idx 到 MoE
            logits_dict = self.fc_patient(patient_emb, domain_expert_ids)

            if self.multi_task:
                # 多任务模式返回对应任务的输出（logits_dict 的 key 是任务索引）
                return logits_dict[task_idx]
            else:
                # 单任务模式返回第 0 个输出（兼容旧接口）
                return logits_dict[0]
        else:
            # w/o MoE 模式
            if self.multi_task:
                return self.fc_patient[task_idx](patient_emb)
            else:
                return self.fc_patient(patient_emb)