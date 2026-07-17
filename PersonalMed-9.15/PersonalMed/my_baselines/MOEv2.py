import torch
import torch.nn as nn
import torch.nn.functional as F

class MoE(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dims,      # 多任务输出维度列表，例如 [50, 30]
        num_domains,      # 领域专家数量，比如 4
        num_tasks,        # 任务数量，比如 2
        hidden_dim,
        dropout_rate=0.1
    ):
        super(MoE, self).__init__()
        self.num_domains = num_domains
        self.num_tasks = num_tasks
        self.output_dims = output_dims
        self.max_output_dim = max(output_dims)

        # 领域专家
        self.domain_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, self.max_output_dim),
                nn.LayerNorm(self.max_output_dim)
            ) for _ in range(num_domains)
        ])

        # 任务专家
        self.task_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.max_output_dim, hidden_dim),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(hidden_dim, output_dims[i])
            ) for i in range(num_tasks)
        ])

        # 门控网络：输出每个专家的权重分数
        self.gating_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_domains)  # 输出 num_domains 个分数
        )

        self.min_other_weight = 0.05
        self.learnable_main_weight = nn.Parameter(torch.tensor(0.9), requires_grad=True)

    def forward(self, x, domain_ids, task=None):
        device = x.device
        batch_size = x.size(0)

        # 计算领域专家输出
        domain_outputs = torch.stack([expert(x) for expert in self.domain_experts], dim=1)  # [B, num_domains, max_output_dim]

        # 门控网络计算专家权重
        gate_scores = self.gating_network(x)  # [B, num_domains]
        gate_probs = torch.sigmoid(gate_scores)  # [B, num_domains]

        expert_weights = torch.zeros((batch_size, self.num_domains), device=device)

        for i in range(batch_size):
            # 取当前病人的专家 id（可能是一个 int，也可能是多个 id 的 tensor）
            main_ids = domain_ids[i]
            if isinstance(main_ids, torch.Tensor):
                main_ids = main_ids.tolist()
            if not isinstance(main_ids, (list, tuple)):
                main_ids = [main_ids]  # 确保是 list

            # 给选中专家分配 learnable 权重
            main_weights = (self.learnable_main_weight * gate_probs[i, main_ids])  # [num_selected_experts]
            main_weights = main_weights / main_weights.sum()  # 归一化

            for idx, mid in enumerate(main_ids):
                expert_weights[i, mid] = main_weights[idx]

            # 剩余专家均分剩余权重
            remaining_weight = max(0.0, 1.0 - expert_weights[i, main_ids].sum().item())
            num_other = self.num_domains - len(main_ids)
            if num_other > 0:
                other_ids = [j for j in range(self.num_domains) if j not in main_ids]
                for j in other_ids:
                    expert_weights[i, j] = remaining_weight / num_other

        # 加权领域专家输出
        domain_output = torch.sum(domain_outputs * expert_weights.unsqueeze(-1), dim=1)

        # 根据 task 参数只返回对应任务专家的输出
        if task == "drug":
            return (self.task_experts[0](domain_output), expert_weights)
        elif task == "diag":
            return (self.task_experts[1](domain_output), expert_weights)
        else:
            task_outputs = [expert(domain_output) for expert in self.task_experts]
            return (task_outputs, expert_weights)




    def get_orthogonality_loss(self):
        """
        计算所有领域专家的第一层权重之间的正交性损失。
        (升级版：基于余弦相似度，向量化高效计算)
        """
        # 1. 将所有专家的第一层权重矩阵堆叠起来 (保持不变)
        all_weights = torch.stack([expert[0].weight for expert in self.domain_experts])

        # 2. 将每个权重矩阵展平为一个长向量 (保持不变)
        flat_weights = all_weights.view(self.num_domains, -1)

        # === 修改核心：从点积改为余弦相似度 ===

        # 3. 对每个专家的权重向量进行 L2 归一化，使其成为单位向量
        #    这是计算余弦相似度的关键一步
        norm_weights = F.normalize(flat_weights, p=2, dim=1)

        # 4. 计算归一化后的权重向量之间的点积矩阵，结果即为余弦相似度矩阵
        #    cosine_matrix[i, j] 代表专家 i 和专家 j 权重向量的余弦相似度
        cosine_matrix = torch.matmul(norm_weights, norm_weights.t())
        
        # 5. 计算损失。我们希望非对角线元素的绝对值都尽可能接近 0
        #    理想情况下，cosine_matrix 应该是一个单位矩阵 (Identity Matrix)
        #    损失 = 矩阵中所有元素绝对值之和 - 对角线元素之和(对角线余弦相似度恒为1)
        #    这等价于所有非对角线元素的绝对值之和
        orth_loss = torch.sum(torch.abs(cosine_matrix)) - self.num_domains
        
        return orth_loss