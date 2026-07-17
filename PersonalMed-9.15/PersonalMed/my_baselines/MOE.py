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
                nn.Linear(hidden_dim, self.max_output_dim)
            ) for _ in range(num_domains)
        ])

        # 任务专家
        self.task_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.max_output_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, output_dims[i])
            ) for i in range(num_tasks)
        ])

        # 门控网络：输出每个专家的权重分数
        self.gating_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_domains)  # 输出 num_domains 个分数
        )

        self.min_other_weight = 0.05  # 剩余专家权重均分
        self.learnable_main_weight = nn.Parameter(torch.tensor(0.9), requires_grad=True)  # 主专家权重

    def forward(self, x, domain_ids):
        device = x.device
        batch_size = x.size(0)

        # 计算所有领域专家输出 (B, D, max_output_dim)
        domain_outputs = torch.stack([expert(x) for expert in self.domain_experts], dim=1)

        # 门控网络计算专家权重分数
        gate_scores = self.gating_network(x)  # [B, num_domains]
        gate_probs = torch.sigmoid(gate_scores)  # [B, num_domains], 范围 (0, 1)

        # 根据 domain_ids 决定主专家权重，其余专家均分 min_other_weight
        expert_weights = torch.zeros((batch_size, self.num_domains), device=device)

        for i in range(batch_size):
            main_id = domain_ids[i]  # 主专家 id
            expert_weights[i, main_id] = self.learnable_main_weight * gate_probs[i, main_id]
            remaining_weight = 1.0 - expert_weights[i, main_id]
            num_other = self.num_domains - 1
            for j in range(self.num_domains):
                if j != main_id:
                    expert_weights[i, j] = remaining_weight / num_other

        # 加权求和领域专家输出
        domain_output = torch.sum(domain_outputs * expert_weights.unsqueeze(-1), dim=1)  # (B, max_output_dim)

        # 每个任务的专家输出
        task_outputs = [expert(domain_output) for expert in self.task_experts]

        # 返回每个任务的最终输出
        final_outputs = {}
        for i in range(self.num_tasks):
            final_outputs[i] = task_outputs[i]

        return final_outputs, expert_weights

    def get_orthogonality_loss(self):
        """领域专家间正交解耦约束损失"""
        loss = 0.0
        for i in range(self.num_domains):
            for j in range(i + 1, self.num_domains):
                wi = self.domain_experts[i][0].weight
                wj = self.domain_experts[j][0].weight
                dot = torch.matmul(wi, wj.T)
                loss += torch.norm(dot, p='fro')
        return loss
