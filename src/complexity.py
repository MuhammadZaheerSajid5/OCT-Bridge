from pathlib import Path
import time
import torch
from .utils import save_json

def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps" and hasattr(torch, "mps"):
        try:
            torch.mps.synchronize()
        except Exception:
            pass

@torch.no_grad()
def measure_complexity(model, device, image_size, out_path, warmup=20, runs=100):
    model.eval()
    params = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    size_bytes = sum(p.numel() * p.element_size() for p in model.state_dict().values())

    dummy = torch.randn(1, 3, image_size, image_size, device=device)
    domain = torch.tensor([1], dtype=torch.long, device=device)

    flops = None
    flops_note = None
    try:
        from fvcore.nn import FlopCountAnalysis
        class Wrapper(torch.nn.Module):
            def __init__(self, m):
                super().__init__()
                self.m = m
            def forward(self, x, d):
                return self.m(x, d)["logits"]
        wrapped = Wrapper(model)
        flops = float(FlopCountAnalysis(wrapped, (dummy, domain)).total())
        flops_note = (
            "fvcore estimate; custom elementwise state recurrences may be only "
            "partially counted. Report as estimated FLOPs."
        )
    except Exception as e:
        flops_note = f"FLOP estimation unavailable: {e}"

    for _ in range(warmup):
        model(dummy, domain)
    _sync(device)

    times = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(runs):
        _sync(device)
        t0 = time.perf_counter()
        model(dummy, domain)
        _sync(device)
        times.append(time.perf_counter() - t0)

    mean_s = sum(times) / len(times)
    result = {
        "parameters": params,
        "trainable_parameters": trainable,
        "model_state_size_mb": size_bytes / (1024**2),
        "estimated_flops": flops,
        "estimated_gflops": None if flops is None else flops / 1e9,
        "flops_note": flops_note,
        "latency_ms_batch1_mean": mean_s * 1000,
        "throughput_images_per_second_batch1": 1.0 / mean_s,
        "device": str(device),
        "input_size": image_size,
    }
    if device.type == "cuda":
        result["peak_cuda_memory_mb"] = torch.cuda.max_memory_allocated() / (1024**2)
    save_json(result, out_path)
    return result
