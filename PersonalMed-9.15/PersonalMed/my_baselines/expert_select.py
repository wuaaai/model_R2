import torch
import torch.nn as nn
import torch.nn.functional as F
from pyhealth.medcode.inner_map import InnerMap

class CCSCM(InnerMap):
    def __init__(self, **kwargs):
        super(CCSCM, self).__init__(vocabulary="CCSCM", **kwargs)

class CCSCMTokenizer:
    def __init__(self):
        # 初始化CCSCM映射器，刷新缓存确保加载
        self.mapper = CCSCM(refresh_cache=True)
        # 触发加载，避免延迟加载异常
        _ = self.mapper.lookup("10")

        # 获取所有CCSCM编码（图节点ID，字符串形式）
        self.vocab = sorted(list(self.mapper.graph.nodes))

        # 编码映射：编码字符串 -> 索引
        self.code2idx = {code: idx + 1 for idx, code in enumerate(self.vocab)}  # +1 留0给padding

        # 解码映射：索引 -> 编码字符串
        self.idx2code = {idx: code for code, idx in self.code2idx.items()}

    def encode(self, codes):
        """
        编码：CCSCM编码列表 → 索引列表
        不存在的编码返回0（padding索引）
        """
        return [self.code2idx.get(code, 0) for code in codes]

    def decode(self, indices):
        """
        解码：索引列表 → CCSCM编码列表
        不存在索引返回None
        """
        return [self.idx2code.get(idx, None) for idx in indices]

    def lookup_name(self, code):
        """
        查询CCSCM编码对应类别名称
        """
        return self.mapper.lookup(code)

    def __contains__(self, code):
        return code in self.code2idx

    def __getitem__(self, code):
        return self.code2idx.get(code, 0)  # 不存在返回0（padding）

class CCSCM_ExpertSelector(nn.Module):
    """
    根据病人CCSCM编码（多次就诊）通过自注意力机制选择专家。
    
    输入: 单个病人的 conditions 两级列表（visit_num × codes_per_visit）
    输出: 该病人概率最大的专家编号
    """
    def __init__(self, num_experts=19, embedding_dim=64):
        super(CCSCM_ExpertSelector, self).__init__()
        self.num_experts = num_experts
        self.embedding_dim = embedding_dim
        self.ccscm_tokenizer = CCSCMTokenizer()  # 编码映射表

        ccscm_vocab_size = len(self.ccscm_tokenizer.code2idx) + 1  # +1是padding索引0
        self.ccscm_embedding = nn.Embedding(ccscm_vocab_size, embedding_dim, padding_idx=0)

        # 自注意力层，注意这里设置 batch_first=True，避免警告
        encoder_layer = nn.TransformerEncoderLayer(d_model=embedding_dim, nhead=4, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=2)

        # 专家分类层
        self.expert_classifier = nn.Linear(embedding_dim, num_experts)

    def forward(self, patient_conditions):
        """
        输入:
            patient_conditions: List[List[str]]
                单个病人，多次就诊，每次就诊多个CCSCM编码字符串
        输出:
            expert_id: int
                概率最大的专家编号
            expert_probs: numpy.ndarray
                专家概率分布
        """
        visit_embeds = []

        for visit_codes in patient_conditions:
            # 将字符串编码转成索引列表
            indices = self.ccscm_tokenizer.encode(visit_codes)
            if len(indices) == 0:
                indices = [0]  # padding索引
            codes_tensor = torch.tensor(indices, dtype=torch.long, device=next(self.parameters()).device)  # (codes_per_visit,)

            # 嵌入
            codes_embed = self.ccscm_embedding(codes_tensor)  # (codes_per_visit, embedding_dim)

            # 平均池化，忽略padding索引0
            mask = (codes_tensor != 0).unsqueeze(-1)  # (codes_per_visit, 1)
            masked_embed = codes_embed * mask
            sum_embed = masked_embed.sum(dim=0)
            valid_count = mask.sum()
            if valid_count == 0:
                visit_embed = torch.zeros(self.embedding_dim, device=codes_embed.device)
            else:
                visit_embed = sum_embed / valid_count  # (embedding_dim,)

            visit_embeds.append(visit_embed)

        # 拼接所有visit，维度 (visit_num, embedding_dim)
        visit_embeds = torch.stack(visit_embeds, dim=0)

        # Transformer要求输入维度是 (batch, seq_len, embed_dim)，这里batch=1
        visit_embeds = visit_embeds.unsqueeze(0)  # (1, visit_num, embedding_dim)

        # 自注意力编码
        attn_output = self.transformer_encoder(visit_embeds)  # (1, visit_num, embedding_dim)

        # 取最后一个visit的表示
        patient_repr = attn_output[0, -1, :]  # (embedding_dim,)

        # 分类
        expert_logits = self.expert_classifier(patient_repr)  # (num_experts,)
        expert_probs = F.softmax(expert_logits, dim=-1)       # (num_experts,)

        expert_id = torch.argmax(expert_probs).item()

        return expert_id, expert_probs.detach().cpu().numpy()

if __name__ == "__main__":
    # 简单测试
    selector = CCSCM_ExpertSelector(num_experts=5)
    # 假设一个病人有3次就诊，每次有几个CCSCM编码字符串
    patient_conditions = [
        ["10", "20", "100"],
        ["30", "40"],
        ["10", "999"]  # 999是不存在编码，会映射成0（padding）
    ]
    expert_id, expert_probs = selector(patient_conditions)
    print("Predicted expert ID:", expert_id)
    print("Expert probabilities:", expert_probs)