"""
模型综合对比实验脚本
对比指标：时间复杂度(理论)、参数量、推理时间、GPU显存占用、推理速度(吞吐量)
"""

import sys
import os
import time
import json
import csv

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'PersonalMed-9.15', 'PersonalMed'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'PersonalMed-9.15'))
os.chdir(os.path.join(os.path.dirname(__file__), '..', '..', 'PersonalMed-9.15', 'PersonalMed'))

import torch
import torch.nn as nn
import numpy as np

# ============================================================
# Mock Tokenizer — 模拟 pyhealth Tokenizer，返回 numpy array
# ============================================================
class MockTokenizer:
    def __init__(self, name, vocab_size, padding_idx=0):
        self.name = name
        self.vocab_size = vocab_size
        self._padding_idx = padding_idx
        self.vocabulary = [f"token_{name}_{i}" for i in range(vocab_size)]

    def get_vocabulary_size(self):
        return self.vocab_size

    def get_padding_index(self):
        return self._padding_idx

    def keys(self):
        return self.__dict__.keys()

    def batch_encode_3d(self, data, max_length=None):
        """
        模拟 pyhealth batch_encode_3d.
        返回 numpy array，shape: (batch, max_visits, max_events)，已 padding.
        max_length 为 (max_visits, max_events) 或单个 int.
        """
        # 确定每个维度的最大长度
        if isinstance(data, list) and len(data) > 0:
            n_patients = len(data)

            # data[i] 是第 i 个 patient 的 visit 列表
            if isinstance(data[0], list):
                # 2 级嵌套: [patient][visit] -> list of event idxs
                max_v = max(len(p) for p in data)
                max_e = 0
                for p in data:
                    for v in p:
                        if isinstance(v, list):
                            max_e = max(max_e, len(v))
                        elif isinstance(v, (int, np.integer)):
                            max_e = max(max_e, 1)

                if max_length is not None:
                    if isinstance(max_length, tuple):
                        max_v = min(max_v, max_length[0])
                    else:
                        max_v = min(max_v, max_length)

                max_e = max(max_e, 1)
                result = np.full((n_patients, max_v, max_e), self._padding_idx, dtype=np.int64)

                for i, patient in enumerate(data):
                    for j, visit in enumerate(patient[:max_v]):
                        if isinstance(visit, list):
                            for k, token in enumerate(visit[:max_e]):
                                if isinstance(token, (int, np.integer)):
                                    result[i, j, k] = min(int(token) % self.vocab_size,
                                                          self.vocab_size - 1)
                        elif isinstance(visit, (int, np.integer)):
                            result[i, j, 0] = min(int(visit) % self.vocab_size,
                                                  self.vocab_size - 1)
                return result

            elif isinstance(data[0], (list, np.ndarray)) and len(data[0]) > 0:
                # 3 级嵌套: [patient][visit][monitor] -> list of event idxs
                # (visit, monitor, event)
                max_v = len(data)
                max_m = max(len(v) for v in data)
                max_e = 0
                for v in data:
                    for m in v:
                        if isinstance(m, list):
                            max_e = max(max_e, len(m))

                if max_length is not None:
                    if isinstance(max_length, tuple):
                        max_v_limit, max_e_limit = max_length
                        max_v = min(max_v, max_v_limit)
                    else:
                        max_v = min(max_v, max_length)

                max_m = max(max_m, 1)
                max_e = max(max_e, 1)
                result = np.full((max_v, max_m, max_e), self._padding_idx, dtype=np.int64)

                for j, visit in enumerate(data[:max_v]):
                    for k, monitor in enumerate(visit):
                        if isinstance(monitor, list):
                            for l, token in enumerate(monitor[:max_e]):
                                if isinstance(token, (int, np.integer)):
                                    result[j, k, l] = min(int(token) % self.vocab_size,
                                                          self.vocab_size - 1)
                        elif isinstance(monitor, (int, np.integer)):
                            result[j, k, 0] = min(int(monitor) % self.vocab_size,
                                                  self.vocab_size - 1)
                return result

        # fallback: return as is
        return data

    def decode(self, idx):
        if idx < len(self.vocabulary):
            return self.vocabulary[idx]
        return f"token_{self.name}_{idx}"


# ============================================================
# 生成 Mock 数据和 Tokenizer
# ============================================================
VOCAB_MAP = {
    'mimic3': {
        'conditions': 4880,
        'procedures': 2450,
        'drugs': 150,
        'lab_item': 750,
        'inj_item': 550,
        'lab_flag': 30,
        'lab_item_visit_graph': 750,
        'inj_item_visit_graph': 550,
        'lab_inj_merged_list': 1300,
        'lab_inj_groups': 1300,
        'weight_patient_graph': 61,
        'age_patient_graph': 61,
    },
    'mimic4': {
        'conditions': 9200,
        'procedures': 3800,
        'drugs': 200,
        'lab_item': 900,
        'inj_item': 650,
        'lab_flag': 35,
        'lab_item_visit_graph': 900,
        'inj_item_visit_graph': 650,
        'lab_inj_merged_list': 1550,
        'lab_inj_groups': 1550,
        'weight_patient_graph': 61,
        'age_patient_graph': 61,
    },
}


def create_mock_tokenizers(dataset='mimic3'):
    v = VOCAB_MAP[dataset]

    visit_tokenizers = {}
    for key in ['conditions', 'procedures', 'drugs']:
        visit_tokenizers[key] = MockTokenizer(key, v[key])

    monitor_tokenizers = {}
    for key in ['lab_item', 'lab_flag', 'inj_amt', 'inj_item',
                'lab_item_visit_graph', 'inj_item_visit_graph',
                'lab_inj_merged_list', 'lab_inj_groups']:
        if key in v:
            monitor_tokenizers[key] = MockTokenizer(key, v[key])

    visit_keys = list(visit_tokenizers.keys())
    monitor_keys = list(monitor_tokenizers.keys())
    output_size = v['drugs']

    return visit_tokenizers, monitor_tokenizers, visit_keys, monitor_keys, output_size, v


def create_mock_heterodata(node_types, n_nodes_per_type, dim=128, device='cpu'):
    """为 PersonalMed 创建 mock HeteroData 图
    n_nodes_per_type: 每种节点类型的节点数 (应与 max_monitors 一致)
    """
    from torch_geometric.data import HeteroData
    data = HeteroData()

    for ntype in node_types:
        data[ntype].x = torch.randn(n_nodes_per_type, dim)

    # 为每种边类型创建 mock 边 (子集采样)
    for src in node_types:
        for tgt in node_types:
            max_edges = min(100, n_nodes_per_type * n_nodes_per_type)
            if max_edges < 2:
                continue
            edge_index = torch.randint(0, n_nodes_per_type, (2, max_edges))
            data[src, 'to', tgt].edge_index = edge_index
            data[src, 'to', tgt].edge_attr = torch.randn(max_edges, 1)
    return data


def create_mock_batch(batch_size=16, fixed_visits=5, fixed_monitors=20, fixed_events=10,
                      visit_keys=None, monitor_keys=None, device='cuda:0'):
    """
    创建固定维度的 mock batch_data，每个 patient 有相同的 visit/monitor/event 数，
    确保 batch_encode_3d 返回的 tensor 可以直接 stack.
    """
    batch = {
        'visit_id': list(range(batch_size)),
        'patient_id': list(range(batch_size)),
    }

    for key in visit_keys:
        batch[key] = [
            [[np.random.randint(0, 5000) for _ in range(fixed_events)]
             for _ in range(fixed_visits)]
            for _ in range(batch_size)
        ]

    for key in monitor_keys:
        batch[key] = [
            [[[np.random.randint(0, 5000) for _ in range(fixed_events)]
              for _ in range(fixed_monitors)]
             for _ in range(fixed_visits)]
            for _ in range(batch_size)
        ]

    # weight 和 age: (patient, visit) 的数值列表
    for key in ['weight', 'age']:
        batch[key] = [
            [round(np.random.uniform(20, 100), 1) for _ in range(fixed_visits)]
            for _ in range(batch_size)
        ]

    # graph 数据 — 为 PersonalMed 创建 mock HeteroData
    # 每种类型的节点数 = fixed_monitors, 与 input_features 的维度匹配
    visit_node_types = ['conditions', 'procedures', 'drugs']

    def _make_graphs(n_graphs, main_type):
        return [create_mock_heterodata(
            [main_type] + visit_node_types,
            n_nodes_per_type=fixed_monitors, dim=128
        ) for _ in range(n_graphs)]

    # lab_item_visit_graph: 每个 patient 的每个 visit 一个 HeteroData
    batch['lab_item_visit_graph'] = [
        _make_graphs(fixed_visits, 'lab_item') for _ in range(batch_size)
    ]

    # inj_item_visit_graph
    batch['inj_item_visit_graph'] = [
        _make_graphs(fixed_visits, 'inj_item') for _ in range(batch_size)
    ]

    # weight_patient_graph: 每个 patient 一个 HeteroData
    batch['weight_patient_graph'] = [
        create_mock_heterodata(['weight'] + visit_node_types, n_nodes_per_type=fixed_monitors, dim=128)
        for _ in range(batch_size)
    ]

    # age_patient_graph
    batch['age_patient_graph'] = [
        create_mock_heterodata(['age'] + visit_node_types, n_nodes_per_type=fixed_monitors, dim=128)
        for _ in range(batch_size)
    ]

    # lab_inj_time_index (TimeSpace 需要)
    batch['lab_inj_time_index'] = [
        [np.random.permutation(fixed_monitors).tolist() for _ in range(fixed_visits)]
        for _ in range(batch_size)
    ]

    return batch


# ============================================================
# 模型初始化
# ============================================================
def init_personalmed(visit_tok, mon_tok, output_size, device, embedding_dim=128, dropout=0.7):
    from models.model import PersonalMed
    return PersonalMed(visit_tok, mon_tok, output_size, device, embedding_dim, dropout)


def init_timespace(visit_tok, mon_tok, output_size, device,
                   embedding_dim=128, dropout=0.7, trans_num_heads=4, trans_num_layers=4):
    from models.TimeSpace import TimeSpace
    return TimeSpace(visit_tok, mon_tok, output_size, device,
                     embedding_dim, dropout, trans_num_heads, trans_num_layers)


def init_multi_dt(visit_tok, mon_tok, output_size, device,
                  embedding_dim=128, dropout=0.6, task='drug_rec', use_moe=True):
    from my_baselines.Multi_DT import Multi_DT
    import utils
    utils._current_dataset_name = 'mimic3'
    utils._is_set_by_main = True
    return Multi_DT(
        visit_tok, mon_tok, output_size,
        device=device, embedding_dim=embedding_dim, dropout=dropout,
        task=task, use_moe=use_moe
    )


# ============================================================
# 测量工具
# ============================================================
def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def detailed_param_count(model):
    details = {}
    for name, param in model.named_parameters():
        top = name.split('.')[0]
        details[top] = details.get(top, 0) + param.numel()
    return details


def measure_gpu_memory(func):
    if not torch.cuda.is_available():
        return 0, 0
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    result = func()
    torch.cuda.synchronize()
    peak = torch.cuda.max_memory_allocated() / (1024 ** 2)
    allocated = torch.cuda.memory_allocated() / (1024 ** 2)
    return allocated, peak


def measure_inference(model, batch_data, task=None, warmup=10, repeats=50):
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        for _ in range(warmup):
            if task:
                _ = model(batch_data, task=task)
            else:
                _ = model(batch_data)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(repeats):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            if task:
                _ = model(batch_data, task=task)
            else:
                _ = model(batch_data)

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    times = np.array(times)
    return np.mean(times), np.std(times)


# ============================================================
# 时间复杂度分析 (理论)
# ============================================================
def analyze_time_complexity():
    return {
        "GRU (baseline)": {
            "total": "O(V * E * D + V * D^2)",
            "bottleneck": "单层 GRU 编码，无 monitor/GNN/Transformer，最轻量",
            "space": "O(V * D + |vocab| * D)",
        },
        "Multi_DT (w/o MoE)": {
            "total": "O(V * E * D + V * D^2)",
            "bottleneck": "多特征 GRU + Feature Attention, 无 monitor/MoE",
            "space": "O(V * D + F * D + |vocab| * D)",
        },
        "Multi_DT (MoE)": {
            "total": "O(V * E * D + V * D^2 + K * D * H_hidden)",
            "bottleneck": "K=19 个领域专家+2个任务专家, 但无 monitor/GNN",
            "space": "O(V * D + K * D * H + |vocab| * D)",
        },
        "PersonalMed": {
            "total": "O(V * M * D^2 + N * D^2 * |E_type| + V * E * D)",
            "bottleneck": "HeteroGNN 消息传递（O(N*D^2)）+ 多特征双层 GRU, 显存消耗大",
            "space": "O(V * M * D + N * D + |vocab| * D)",
        },
        "TimeSpace": {
            "total": "O(V * M * S * (E^2 * D + E * D^2) + V * D^2)",
            "bottleneck": "4层 Transformer 自注意力(O(E^2*D)) + 2个 GE 可学习权重矩阵",
            "space": "O(V * M * E * D + S * E^2)",
        },
    }


# ============================================================
# 主实验
# ============================================================
def run_experiment():
    results_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(results_dir, exist_ok=True)

    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f"设备: {device} ({gpu_name})")
    print(f"PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}")

    dataset_name = 'mimic3'
    embedding_dim = 128

    # 创建 mock 环境
    visit_tok, mon_tok, visit_keys, mon_keys, output_size, vocab_info = \
        create_mock_tokenizers(dataset_name)
    print(f"\n词汇表规模: {json.dumps(vocab_info, indent=2)}")
    print(f"Label 维度: {output_size}")

    # 构建 batch data (固定维度，适配所有模型)
    B, V, M, E = 16, 5, 20, 10
    batch_data = create_mock_batch(
        batch_size=B, fixed_visits=V, fixed_monitors=M, fixed_events=E,
        visit_keys=visit_keys, monitor_keys=mon_keys, device=device
    )

    # ================================================================
    # 1. 时间复杂度理论分析
    # ================================================================
    print("\n" + "=" * 70)
    print("1. 时间复杂度理论分析")
    print("=" * 70)
    complexity = analyze_time_complexity()
    with open(os.path.join(results_dir, 'complexity_analysis.txt'), 'w', encoding='utf-8') as f:
        f.write("模型时间复杂度理论分析\n")
        f.write(f"符号: V=visit({V}), M=monitor({M}), E=event({E}), D=embedding({embedding_dim})\n")
        f.write(f"      N=图中节点数, K=expert数, H=hidden_dim, S=Transformer层数\n\n")
        for name, c in complexity.items():
            f.write(f"\n--- {name} ---\n")
            for k, v in c.items():
                f.write(f"  {k}: {v}\n")
            print(f"\n{name}: {c['total']}")
            print(f"  瓶颈: {c['bottleneck']}")

    # ================================================================
    # 2. & 3. 参数量 + 推理性能 (逐个模型初始化、测试)
    # ================================================================
    models_config = [
        {'name': 'Multi_DT (MoE)', 'init': init_multi_dt,
         'kwargs': dict(visit_tok=visit_tok, mon_tok=mon_tok, output_size=output_size,
                        device=device, embedding_dim=embedding_dim, dropout=0.6,
                        task='drug_rec', use_moe=True),
         'forward_task': 'drug'},
        {'name': 'Multi_DT (w/o MoE)', 'init': init_multi_dt,
         'kwargs': dict(visit_tok=visit_tok, mon_tok=mon_tok, output_size=output_size,
                        device=device, embedding_dim=embedding_dim, dropout=0.6,
                        task='drug_rec', use_moe=False),
         'forward_task': 'drug'},
        {'name': 'PersonalMed', 'init': init_personalmed,
         'kwargs': dict(visit_tok=visit_tok, mon_tok=mon_tok, output_size=output_size,
                        device=device, embedding_dim=embedding_dim),
         'forward_task': None},
        {'name': 'TimeSpace', 'init': init_timespace,
         'kwargs': dict(visit_tok=visit_tok, mon_tok=mon_tok, output_size=output_size,
                        device=device, embedding_dim=embedding_dim),
         'forward_task': None},
    ]

    all_results = []

    print("\n" + "=" * 70)
    print("2. 参数量 + 3. 推理性能对比")
    print("=" * 70)

    for cfg in models_config:
        print(f"\n{'='*50}")
        print(f"模型: {cfg['name']}")
        print(f"{'='*50}")

        try:
            model = cfg['init'](**cfg['kwargs']).to(device)
            model.eval()
        except torch.cuda.OutOfMemoryError:
            print(f"  模型加载 OOM, 尝试 CPU 统计参数...")
            torch.cuda.empty_cache()
            model = cfg['init'](**cfg['kwargs']).to('cpu')
            model.eval()
        except Exception as e:
            print(f"  初始化失败: {e}")
            import traceback
            traceback.print_exc()
            continue

        # --- 参数量 ---
        total_p, trainable_p = count_parameters(model)
        details = detailed_param_count(model)
        param_M = total_p / 1e6
        print(f"  总参数: {total_p:,} ({param_M:.2f}M)")
        print(f"  模块分布: {json.dumps({k: f'{v/1e6:.2f}M' for k, v in sorted(details.items(), key=lambda x: -x[1])})}")

        # --- 模型大小 (MB) ---
        tmp_path = os.path.join(results_dir, '_temp_model.pt')
        torch.save(model.state_dict(), tmp_path)
        model_size_mb = os.path.getsize(tmp_path) / (1024 * 1024)
        os.remove(tmp_path)
        print(f"  模型文件大小: {model_size_mb:.2f} MB")

        # --- GPU 显存 ---
        def fwd_pass():
            with torch.no_grad():
                if cfg['forward_task']:
                    return model(batch_data, task=cfg['forward_task'])
                else:
                    return model(batch_data)

        alloc_mb, peak_mb = 0, 0
        try:
            alloc_mb, peak_mb = measure_gpu_memory(fwd_pass)
            print(f"  前向传播显存: allocated={alloc_mb:.1f} MiB, peak={peak_mb:.1f} MiB")
        except torch.cuda.OutOfMemoryError:
            print(f"  前向传播 OOM (模型过大，超出GPU显存)")
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  显存测试失败: {e}")

        # --- 推理时间 ---
        try:
            avg_ms, std_ms = measure_inference(model, batch_data, task=cfg['forward_task'],
                                                warmup=10, repeats=50)
            throughput = B / (avg_ms / 1000)
            print(f"  推理时间: {avg_ms:.2f} ± {std_ms:.2f} ms (BS={B})")
            print(f"  吞吐量: {throughput:.1f} samples/s")
        except torch.cuda.OutOfMemoryError:
            print(f"  推理 OOM")
            avg_ms, std_ms, throughput = 'OOM', 'OOM', 'OOM'
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  推理测试失败: {e}")
            avg_ms, std_ms, throughput = 'N/A', 'N/A', 'N/A'

        # --- 多 batch_size 测试 ---
        bs_results = []
        oom_detected = (avg_ms == 'OOM')
        for bs in [8, 16, 32, 64, 128]:
            if oom_detected:
                bs_results.append({'bs': bs, 'time_ms': 'OOM', 'throughput': 'OOM'})
                continue
            try:
                bs_batch = create_mock_batch(
                    batch_size=bs, fixed_visits=V, fixed_monitors=M, fixed_events=E,
                    visit_keys=visit_keys, monitor_keys=mon_keys, device=device
                )
                avg_t, _ = measure_inference(model, bs_batch, task=cfg['forward_task'],
                                             warmup=5, repeats=20)
                tp = bs / (avg_t / 1000)
                bs_results.append({'bs': bs, 'time_ms': round(avg_t, 2), 'throughput': round(tp, 1)})
                print(f"    BS={bs:3d}: {avg_t:8.2f}ms,  {tp:8.1f} samples/s")
            except torch.cuda.OutOfMemoryError:
                print(f"    BS={bs:3d}: OOM")
                bs_results.append({'bs': bs, 'time_ms': 'OOM', 'throughput': 'OOM'})
                torch.cuda.empty_cache()
            except Exception as e:
                print(f"    BS={bs:3d}: Error - {e}")
                bs_results.append({'bs': bs, 'time_ms': str(e)[:30], 'throughput': 'N/A'})

        all_results.append({
            'model': cfg['name'],
            'total_params': total_p,
            'params_M': round(param_M, 2),
            'model_size_MB': round(model_size_mb, 2),
            'gpu_alloc_mib': round(alloc_mb, 1),
            'gpu_peak_mib': round(peak_mb, 1),
            'inference_ms': round(avg_ms, 2) if isinstance(avg_ms, float) else avg_ms,
            'inference_std_ms': round(std_ms, 2) if isinstance(std_ms, float) else std_ms,
            'throughput_bs16': round(throughput, 1) if isinstance(throughput, float) else throughput,
            'bs_scaling': bs_results,
            'param_details': {k: round(v/1e6, 2) for k, v in details.items()},
        })

        # 清理
        del model
        torch.cuda.empty_cache()

    # ================================================================
    # 4. 导出汇总结果
    # ================================================================
    print("\n" + "=" * 70)
    print("4. 导出结果")
    print("=" * 70)

    # CSV
    with open(os.path.join(results_dir, 'parameters.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'total_params', 'params_M', 'model_size_MB'])
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in ['model', 'total_params', 'params_M', 'model_size_MB']})

    with open(os.path.join(results_dir, 'inference_results.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'batch_size', 'time_ms', 'throughput'])
        writer.writeheader()
        for r in all_results:
            for bs_r in r['bs_scaling']:
                writer.writerow({
                    'model': r['model'],
                    'batch_size': bs_r['bs'],
                    'time_ms': bs_r['time_ms'],
                    'throughput': bs_r['throughput'],
                })

    with open(os.path.join(results_dir, 'gpu_memory.csv'), 'w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=['model', 'gpu_alloc_mib', 'gpu_peak_mib'])
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r[k] for k in ['model', 'gpu_alloc_mib', 'gpu_peak_mib']})

    # 汇总报告
    with open(os.path.join(results_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write("=" * 70 + "\n")
        f.write("模型综合对比实验汇总报告\n")
        f.write(f"设备: {device} ({gpu_name})\n")
        f.write(f"数据集: {dataset_name}, Embedding dim: {embedding_dim}\n")
        f.write(f"测试维度: V={V}, M={M}, E={E}, BS={B}\n")
        f.write("=" * 70 + "\n\n")

        f.write("--- 参数量与模型大小 ---\n")
        f.write(f"{'模型':<25} {'总参数':>12} {'大小(M)':>8} {'文件(MB)':>8}\n")
        f.write("-" * 58 + "\n")
        for r in all_results:
            f.write(f"{r['model']:<25} {r['total_params']:>12,} {r['params_M']:>8.2f} {r['model_size_MB']:>8.2f}\n")

        f.write("\n--- GPU 显存占用 (BS=16) ---\n")
        f.write(f"{'模型':<25} {'分配(MiB)':>10} {'峰值(MiB)':>10}\n")
        f.write("-" * 48 + "\n")
        for r in all_results:
            f.write(f"{r['model']:<25} {r['gpu_alloc_mib']:>10.1f} {r['gpu_peak_mib']:>10.1f}\n")

        f.write("\n--- 推理性能 (BS=16) ---\n")
        f.write(f"{'模型':<25} {'时间(ms)':>10} {'吞吐量':>12}\n")
        f.write("-" * 50 + "\n")
        for r in all_results:
            f.write(f"{r['model']:<25} {str(r['inference_ms']):>10} {str(r['throughput_bs16']):>12}\n")

        f.write("\n--- 时间复杂度排序 (低→高) ---\n")
        for i, (name, c) in enumerate(complexity.items(), 1):
            f.write(f"{i}. {name}: {c['total']}\n")

    # 汇总 JSON
    with open(os.path.join(results_dir, 'full_results.json'), 'w', encoding='utf-8') as f:
        json.dump(all_results, f, ensure_ascii=False, indent=2)

    print(f"\n结果保存至: {results_dir}/")
    for fn in ['summary.txt', 'parameters.csv', 'inference_results.csv',
               'gpu_memory.csv', 'complexity_analysis.txt', 'full_results.json']:
        print(f"  - {fn}")

    # 打印最终对比表
    print("\n" + "=" * 70)
    print("最终对比汇总")
    print("=" * 70)
    print(f"{'模型':<25} {'参数(M)':>8} {'显存峰值':>10} {'推理(ms)':>10} {'吞吐量':>10}")
    print("-" * 68)
    for r in all_results:
        print(f"{r['model']:<25} {r['params_M']:>8.2f} {r['gpu_peak_mib']:>8.1f}MiB "
              f"{str(r['inference_ms']):>10} {str(r['throughput_bs16']):>10}")

    return all_results


if __name__ == '__main__':
    run_experiment()
