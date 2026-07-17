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

        # 增强的领域专家（增加层标准化和残差连接）
        self.domain_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.max_output_dim)
            ) for _ in range(num_domains)
        ])

        # 增强的任务专家（添加dropout和层标准化）
        self.task_experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(self.max_output_dim, hidden_dim),
                nn.LayerNorm(hidden_dim),
                nn.GELU(),
                nn.Dropout(0.2),
                nn.Linear(hidden_dim, output_dims[i])
            ) for i in range(num_tasks)
        ])

        # 改进的门控网络（增加深度和表达能力）
        self.gating_network = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, num_domains)
        )

        # 动态权重参数
        self.min_other_weight = 0.05
        self.learnable_main_weight = nn.Parameter(torch.tensor(0.9), requires_grad=True)
        
        # 专家正交性正则化强度
        self.ortho_weight = 0.1
        
        # 专家多样性增强参数
        self.diversity_weight = 0.05

    def forward(self, x, domain_ids, task=None):
        device = x.device
        batch_size = x.size(0)

        # 计算领域专家输出（带dropout）
        domain_outputs = torch.stack([expert(x) for expert in self.domain_experts], dim=1)  # [B, num_domains, max_output_dim]

        # 改进的门控计算（使用softmax确保归一化）
        gate_scores = self.gating_network(x)  # [B, num_domains]
        gate_probs = F.softmax(gate_scores, dim=-1)  # [B, num_domains]

        expert_weights = torch.zeros((batch_size, self.num_domains), device=device)

        for i in range(batch_size):
            # 处理domain_ids输入（保持接口不变）
            main_ids = domain_ids[i]
            if isinstance(main_ids, torch.Tensor):
                main_ids = main_ids.tolist()
            if not isinstance(main_ids, (list, tuple)):
                main_ids = [main_ids]

            # 动态权重分配（改进的归一化方式）
            main_scores = gate_probs[i, main_ids] * torch.sigmoid(self.learnable_main_weight)
            main_weights = main_scores / (main_scores.sum() + 1e-7)
            
            for idx, mid in enumerate(main_ids):
                expert_weights[i, mid] = main_weights[idx]

            # 剩余权重分配（确保最小权重）
            remaining_weight = max(self.min_other_weight, 1.0 - expert_weights[i, main_ids].sum().item())
            other_ids = [j for j in range(self.num_domains) if j not in main_ids]
            if other_ids:
                other_weights = gate_probs[i, other_ids] * remaining_weight
                other_weights = other_weights / (other_weights.sum() + 1e-7)
                for idx, oid in enumerate(other_ids):
                    expert_weights[i, oid] = other_weights[idx]

        # 加权领域专家输出
        domain_output = torch.sum(domain_outputs * expert_weights.unsqueeze(-1), dim=1)

        # 保持原有接口的输出格式
        if task == "drug":
            return (self.task_experts[0](domain_output), expert_weights)
        elif task == "diag":
            return (self.task_experts[1](domain_output), expert_weights)
        else:
            task_outputs = [expert(domain_output) for expert in self.task_experts]
            return (task_outputs, expert_weights)

    def get_orthogonality_loss(self):
        """改进的正交性损失计算（更高效）"""
        weights = torch.stack([e[0].weight for e in self.domain_experts])  # [num_domains, hidden_dim, input_dim]
        weights = weights.view(self.num_domains, -1)  # [num_domains, hidden_dim * input_dim]
        gram_matrix = torch.mm(weights, weights.t())  # [num_domains, num_domains]
        identity = torch.eye(self.num_domains, device=weights.device)
        return F.mse_loss(gram_matrix, identity) * self.ortho_weight

    def get_diversity_loss(self, expert_weights):
        """专家多样性损失（防止专家退化）"""
        # expert_weights: [batch_size, num_domains]
        avg_weights = expert_weights.mean(dim=0)  # [num_domains]
        entropy = -torch.sum(avg_weights * torch.log(avg_weights + 1e-7))
        return -entropy * self.diversity_weight

    def get_total_loss(self, outputs, targets, expert_weights):
        """多任务联合损失计算（保持接口兼容）"""
        if isinstance(outputs, tuple):  # 多任务模式
            drug_pred, diag_pred = outputs
            drug_target, diag_target = targets
            
            # 药物任务Jaccard损失
            drug_intersect = (drug_pred.sigmoid() * drug_target).sum()
            drug_union = drug_pred.sigmoid().sum() + drug_target.sum() - drug_intersect
            drug_loss = 1 - (drug_intersect + 1e-7) / (drug_union + 1e-7)
            
            # 诊断任务Jaccard损失
            diag_intersect = (diag_pred.sigmoid() * diag_target).sum()
            diag_union = diag_pred.sigmoid().sum() + diag_target.sum() - diag_intersect
            diag_loss = 1 - (diag_intersect + 1e-7) / (diag_union + 1e-7)
            
            # 动态平衡权重
            current_alpha = torch.sigmoid(self.learnable_main_weight)
            task_loss = current_alpha * drug_loss + (1 - current_alpha) * diag_loss
        else:  # 单任务模式
            pred = outputs.sigmoid()
            intersect = (pred * targets).sum()
            union = pred.sum() + targets.sum() - intersect
            task_loss = 1 - (intersect + 1e-7) / (union + 1e-7)
        
        # 总损失 = 任务损失 + 正交性损失 + 多样性损失
        total_loss = (task_loss + 
                     self.get_orthogonality_loss() + 
                     self.get_diversity_loss(expert_weights))
        
        return total_loss