"""
Main experiment: model comparison
Metrics: time complexity / parameter count / inference time / GPU memory / throughput
"""

import sys, os, time, json, csv
import torch, numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'PersonalMed-9.15', 'PersonalMed'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', 'PersonalMed-9.15'))
os.chdir(os.path.join(os.path.dirname(__file__), '..', '..', 'PersonalMed-9.15', 'PersonalMed'))


# ============================================================
# Mock Tokenizer
# ============================================================
class MockTokenizer:
    def __init__(self, name, vocab_size, pad=0):
        self.vocab_size = vocab_size
        self._padding_idx = pad

    def get_vocabulary_size(self): return self.vocab_size
    def get_padding_index(self): return self._padding_idx
    def keys(self): return []

    def batch_encode_3d(self, data, max_length=None):
        if isinstance(data, list) and len(data) > 0 and isinstance(data[0], list):
            n0 = len(data)
            if isinstance(data[0][0], list):
                # 2-level: [patient][visit] -> events
                max_v = max(len(p) for p in data)
                max_e = max((len(v) for p in data for v in p if isinstance(v, list)), default=1)
                result = np.full((n0, max_v, max_e), self._padding_idx, dtype=np.int64)
                for i, p in enumerate(data):
                    for j, v in enumerate(p[:max_v]):
                        for k, t in enumerate(v[:max_e] if isinstance(v, list) else [v]):
                            result[i, j, k] = min(int(t) % self.vocab_size, self.vocab_size - 1)
                return result
            elif isinstance(data[0][0], list):
                # 3-level: [visit][monitor] -> events
                max_v = len(data)
                max_m = max(len(v) for v in data)
                max_e = max((len(m) for v in data for m in v if isinstance(m, list)), default=1)
                if max_length and isinstance(max_length, tuple):
                    max_v = min(max_v, max_length[0])
                result = np.full((max_v, max_m, max_e), self._padding_idx, dtype=np.int64)
                for j, v in enumerate(data[:max_v]):
                    for k, m in enumerate(v):
                        for l, t in enumerate(m[:max_e] if isinstance(m, list) else [m]):
                            result[j, k, l] = min(int(t) % self.vocab_size, self.vocab_size - 1)
                return result
        return data

    def decode(self, idx): return f"t{idx}"


# ============================================================
# Data factory
# ============================================================
VOCAB = {
    'mimic3': {'conditions': 4880, 'procedures': 2450, 'drugs': 150, 'lab_item': 750,
               'inj_item': 550, 'lab_flag': 30, 'lab_item_visit_graph': 750,
               'inj_item_visit_graph': 550, 'lab_inj_merged_list': 1300, 'lab_inj_groups': 1300},
}


def make_tokenizers(dataset='mimic3'):
    v = VOCAB[dataset]
    vt = {k: MockTokenizer(k, v[k]) for k in ['conditions', 'procedures', 'drugs']}
    mt = {k: MockTokenizer(k, v[k]) for k in ['lab_item', 'lab_flag', 'inj_item',
          'lab_item_visit_graph', 'inj_item_visit_graph', 'lab_inj_merged_list', 'lab_inj_groups']}
    return vt, mt, list(vt.keys()), list(mt.keys()), v['drugs']


def make_batch(bs=16, V=5, M=20, E=10, vk=None, mk=None):
    b = {'visit_id': list(range(bs)), 'patient_id': list(range(bs))}
    for k in vk:
        b[k] = [[[np.random.randint(0, 5000) for _ in range(E)] for _ in range(V)] for _ in range(bs)]
    for k in mk:
        b[k] = [[[[np.random.randint(0, 5000) for _ in range(E)] for _ in range(M)]
                  for _ in range(V)] for _ in range(bs)]
    for k in ['weight', 'age']:
        b[k] = [[round(np.random.uniform(20, 100), 1) for _ in range(V)] for _ in range(bs)]

    # Mock HeteroData graphs for PersonalMed
    from torch_geometric.data import HeteroData
    nodes = ['conditions', 'procedures', 'drugs']

    def _g(main_type, n_graphs):
        gs = []
        for _ in range(n_graphs):
            g = HeteroData()
            for nt in [main_type] + nodes:
                g[nt].x = torch.randn(M, 128)
            for s in [main_type] + nodes:
                for t in [main_type] + nodes:
                    g[s, 'to', t].edge_index = torch.randint(0, M, (2, 50))
                    g[s, 'to', t].edge_attr = torch.randn(50, 1)
            gs.append(g)
        return gs

    b['lab_item_visit_graph'] = [_g('lab_item', V) for _ in range(bs)]
    b['inj_item_visit_graph'] = [_g('inj_item', V) for _ in range(bs)]
    b['weight_patient_graph'] = [_g('weight', 1)[0] for _ in range(bs)]
    b['age_patient_graph'] = [_g('age', 1)[0] for _ in range(bs)]
    b['lab_inj_time_index'] = [[np.random.permutation(M).tolist() for _ in range(V)] for _ in range(bs)]
    return b


# ============================================================
# Measurement
# ============================================================
def count_params(model):
    t = sum(p.numel() for p in model.parameters())
    r = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return t, r


def measure(model, batch, task=None, warmup=10, repeats=50):
    dev = next(model.parameters()).device
    model.eval()
    has_cuda = torch.cuda.is_available()

    with torch.no_grad():
        for _ in range(warmup):
            model(batch, task=task) if task else model(batch)
        if has_cuda: torch.cuda.synchronize()

    times = []
    with torch.no_grad():
        for _ in range(repeats):
            if has_cuda: torch.cuda.synchronize()
            t0 = time.perf_counter()
            model(batch, task=task) if task else model(batch)
            if has_cuda: torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000)

    return np.mean(times), np.std(times)


def measure_gpu(model, batch, task=None):
    """Measure GPU memory delta for one forward pass (MiB)"""
    if not torch.cuda.is_available():
        return 0
    model.eval()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()
    mem_before = torch.cuda.memory_allocated()

    with torch.no_grad():
        out = model(batch, task=task) if task else model(batch)
    torch.cuda.synchronize()
    mem_after = torch.cuda.memory_allocated()

    return (mem_after - mem_before) / 1024**2


# ============================================================
# Model init
# ============================================================
def init_models(vt, mt, out_sz, dev, dim=128):
    import utils
    utils._current_dataset_name = 'mimic3'
    utils._is_set_by_main = True

    models = []

    from my_baselines.Multi_DT import Multi_DT
    m = Multi_DT(vt, mt, out_sz, device=dev, embedding_dim=dim, dropout=0.6,
                 task='drug_rec', use_moe=False).to(dev)
    models.append(('Multi_DT (w/o MoE)', m, 'drug'))

    m = Multi_DT(vt, mt, out_sz, device=dev, embedding_dim=dim, dropout=0.6,
                 task='drug_rec', use_moe=True).to(dev)
    models.append(('Multi_DT (MoE)', m, 'drug'))

    from models.TimeSpace import TimeSpace
    m = TimeSpace(vt, mt, out_sz, dev, embedding_dim=dim, dropout=0.7,
                  trans_num_heads=4, trans_num_layers=4).to(dev)
    models.append(('TimeSpace', m, None))

    try:
        from models.model import PersonalMed
        m = PersonalMed(vt, mt, out_sz, dev, embedding_dim=dim).to(dev)
        models.append(('PersonalMed', m, None))
    except torch.cuda.OutOfMemoryError:
        print("PersonalMed OOM, skip")
        torch.cuda.empty_cache()

    return models


# ============================================================
# Complexity analysis
# ============================================================
def complexity_report():
    return [
        ('Multi_DT (w/o MoE)', 'O(V*E*D + V*D^2)',
         'GRU + Feature Attention, no monitor, no MoE'),
        ('Multi_DT (MoE)', 'O(V*E*D + V*D^2 + K*D*H)',
         '+ 19 domain experts + 2 task experts, no monitor/GNN'),
        ('PersonalMed', 'O(V*M*D^2 + N*D^2*|E_type|)',
         'HeteroGNN + dual GRU per feature, RelationEmbedding = 2.8B params'),
        ('TimeSpace', 'O(V*M*S*(E^2*D + E*D^2) + V*D^2)',
         '4-layer Transformer self-attn + GE weights, bottleneck at O(E^2*D)'),
    ]


# ============================================================
# Main
# ============================================================
def main():
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'results')
    os.makedirs(out_dir, exist_ok=True)

    dev = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'
    print(f"Device: {gpu} | PyTorch {torch.__version__}")

    vt, mt, vk, mk, out_sz = make_tokenizers('mimic3')
    B, V, M, E = 16, 5, 20, 10
    batch = make_batch(bs=B, V=V, M=M, E=E, vk=vk, mk=mk)

    # ---- Complexity ----
    print("\n" + "=" * 65)
    print("1. Time Complexity (V=visit, M=monitor, E=event, D=dim)")
    print("=" * 65)
    for name, total, note in complexity_report():
        print(f"  {name:<22s} {total}")
        print(f"  {'':22s} -> {note}")

    # ---- Params + Inference ----
    print("\n" + "=" * 65)
    print("2. Parameter Count / Inference Time / GPU Memory")
    print("=" * 65)

    models = init_models(vt, mt, out_sz, dev)
    results = []

    for name, model, task in models:
        print(f"\n--- {name} ---")
        model.eval()

        # Params
        total_p, _ = count_params(model)
        tmp = os.path.join(out_dir, '_tmp.pt')
        torch.save(model.state_dict(), tmp)
        size_mb = os.path.getsize(tmp) / 1024**2
        os.remove(tmp)
        print(f"  Params: {total_p:,} ({total_p/1e6:.2f}M) | File: {size_mb:.1f}MB")

        # GPU memory
        try:
            peak_mib = measure_gpu(model, batch, task=task)
            print(f"  GPU delta: {peak_mib:.1f} MiB")
        except Exception as e:
            peak_mib = 'ERR'
            print(f"  GPU: {e}")

        # Inference
        try:
            if peak_mib == 'OOM' or peak_mib == 'ERR':
                avg_ms, std_ms, tp = 'ERR', 'ERR', 'ERR'
                print(f"  Inference: skipped (GPU error)")
            else:
                avg_ms, std_ms = measure(model, batch, task=task, warmup=10, repeats=50)
                tp = B / (avg_ms / 1000)
                print(f"  Inference: {avg_ms:.2f} +/- {std_ms:.2f}ms | Throughput: {tp:.0f} samples/s")
        except torch.cuda.OutOfMemoryError:
            avg_ms, std_ms, tp = 'OOM', 'OOM', 'OOM'
            print(f"  Inference: OOM")
            torch.cuda.empty_cache()
        except Exception as e:
            avg_ms, std_ms, tp = 'ERR', 'ERR', 'ERR'
            print(f"  Error: {e}")

        results.append({
            'model': name, 'params_M': round(total_p/1e6, 2), 'size_MB': round(size_mb, 1),
            'time_ms': avg_ms if isinstance(avg_ms, str) else round(avg_ms, 2),
            'std_ms': std_ms if isinstance(std_ms, str) else round(std_ms, 2),
            'throughput': tp if isinstance(tp, str) else round(tp, 1),
            'gpu_mib': peak_mib if isinstance(peak_mib, str) else round(peak_mib, 1),
        })

        # Multi batch-size
        oom = isinstance(avg_ms, str)
        print(f"  {'BS':<6} {'Time(ms)':<12} {'Throughput':<14}")
        for bs in [8, 16, 32, 64, 128]:
            if oom:
                print(f"  {bs:<6} {'-':<12} {'-':<14}")
                continue
            try:
                bb = make_batch(bs=bs, V=V, M=M, E=E, vk=vk, mk=mk)
                t, _ = measure(model, bb, task=task, warmup=5, repeats=20)
                print(f"  {bs:<6} {t:8.2f}ms   {bs/(t/1000):8.0f} samples/s")
            except torch.cuda.OutOfMemoryError:
                print(f"  {bs:<6} {'OOM':<12} {'-':<14}")
                torch.cuda.empty_cache()
                break

        del model
        torch.cuda.empty_cache()

    # ---- Summary ----
    print("\n" + "=" * 85)
    print(f"{'Model':<22s} {'Params(M)':>8} {'File(MB)':>8} {'Time(ms)':>10} {'Thruput/s':>10} {'GPU(MiB)':>10}")
    print("-" * 85)
    for r in results:
        print(f"{r['model']:<22s} {r['params_M']:>8.2f} {r['size_MB']:>8.1f} "
              f"{str(r['time_ms']):>10} {str(r['throughput']):>10} {str(r['gpu_mib']):>10}")

    # ---- Export ----
    with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Device: {gpu}\n")
        f.write(f"{'Model':<22} {'Params(M)':>8} {'File(MB)':>8} {'Time(ms)':>10} {'Thruput/s':>10} {'GPU(MiB)':>10}\n")
        f.write("-" * 85 + "\n")
        for r in results:
            f.write(f"{r['model']:<22} {r['params_M']:>8.2f} {r['size_MB']:>8.1f} "
                    f"{str(r['time_ms']):>10} {str(r['throughput']):>10} {str(r['gpu_mib']):>10}\n")
        f.write("\n--- Time Complexity ---\n")
        for name, total, note in complexity_report():
            f.write(f"{name}: {total} -- {note}\n")

    with open(os.path.join(out_dir, 'results.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"\nResults: {out_dir}/")


if __name__ == '__main__':
    main()
