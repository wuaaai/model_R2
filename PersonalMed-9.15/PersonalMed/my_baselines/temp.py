import torch
import torch.nn as nn
import torch.nn.functional as F


class MoE(nn.Module):
    def __init__(
        self,
        input_dim,
        output_dims,      # 多任务输出维度列表，例如 [50, 30]
        num_domains,      # 领域专家数量，比如19
        num_tasks,        # 任务数量，比如2
        hidden_dim,       # 这里虽然传进来，但不用了
    ):
        super(MoE, self).__init__()
        self.num_domains = num_domains
        self.num_tasks = num_tasks
        self.output_dims = output_dims
        self.max_output_dim = max(output_dims)

        # ========= 领域专家网络（单层线性） =========
        self.domain_experts = nn.ModuleList([
            nn.Linear(input_dim, self.max_output_dim) for _ in range(num_domains)
        ])

        # ========= 任务专家网络（单层线性） =========
        self.task_experts = nn.ModuleList([
            nn.Linear(input_dim, output_dims[i]) for i in range(num_tasks)
        ])

        # ========= 可学习的任务-领域专家连接权重矩阵 =========
        self.domain_task_weight = nn.Parameter(torch.ones(num_tasks, num_domains))

    def forward(self, x, domain_ids):
        """
        :param x: Tensor [batch_size, input_dim]
        :param domain_ids: Tensor [batch_size]，每个样本对应的领域专家编号(0~num_domains-1)
        :return: dict，key为任务索引，value为对应任务输出Tensor [batch_size, output_dim]
        """
        device = x.device
        domain_ids = domain_ids.to(device)
        batch_size = x.size(0)
        self._last_input = x  # 缓存输入用于后续loss计算

        # 计算所有领域专家输出 (B, D, max_output_dim)
        domain_outputs = torch.stack([expert(x) for expert in self.domain_experts], dim=1)

        # 构造领域专家门控权重：主专家权重0.8，其它专家均分0.2
        expert_weights = torch.full((batch_size, self.num_domains), 0.2 / (self.num_domains - 1), device=device)
        expert_weights.scatter_(1, domain_ids.unsqueeze(1), 0.8)  # (B, D)

        # 加权求和领域专家输出，得到 (B, max_output_dim)
        domain_output = torch.sum(domain_outputs * expert_weights.unsqueeze(-1), dim=1)

        # 计算所有任务专家输出 (B, output_dims[i])
        task_outputs = [expert(x) for expert in self.task_experts]

        # 计算任务专家权重 (B, T)，softmax 保证权重归一
        task_weights = torch.softmax(self.domain_task_weight[:, domain_ids].transpose(0, 1), dim=1)  # (B, T)

        final_outputs = {}
        for i in range(self.num_tasks):
            # 取领域专家输出对应任务的维度
            domain_out_task = domain_output[:, :self.output_dims[i]]  # (B, output_dims[i])
            # 任务专家输出
            task_out_task = task_outputs[i]  # (B, output_dims[i])
            # 当前任务权重 (B, 1)
            task_weight_i = task_weights[:, i].unsqueeze(-1)
            # 融合领域专家输出和任务专家输出
            final_out = domain_out_task + task_weight_i * task_out_task
            final_outputs[i] = final_out

        return final_outputs

    def get_orthogonality_loss(self):
        """领域专家间正交解耦约束损失"""
        loss = 0.0
        for i in range(self.num_domains):
            for j in range(i + 1, self.num_domains):
                wi = self.domain_experts[i].weight
                wj = self.domain_experts[j].weight
                dot = torch.matmul(wi, wj.T)
                loss += torch.norm(dot, p='fro')
        return loss
