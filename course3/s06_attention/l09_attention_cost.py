import math
import time

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed


def attention(q, k, v):
    T, d = q.shape[-2:]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    tril = torch.tril(torch.ones(T, T, device=q.device))
    scores = scores.masked_fill(tril == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v, weights


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_attention(q, k, v, device, repeats=20):
    attention(q, k, v)
    sync(device)
    start = time.perf_counter()
    for _ in range(repeats):
        attention(q, k, v)
    sync(device)
    elapsed = time.perf_counter() - start
    return elapsed * 1000 / repeats


def measure_memory(q, k, v, device):
    if device.type == "cpu":
        return None, None

    sync(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
    else:
        before = torch.mps.current_allocated_memory()

    out, weights = attention(q, k, v)
    sync(device)
    if device.type == "cuda":
        added = torch.cuda.max_memory_allocated() - before
        method = "peak"
    else:
        added = torch.mps.current_allocated_memory() - before
        method = "sampled"

    del out, weights
    if device.type == "cuda":
        torch.cuda.empty_cache()
    else:
        torch.mps.empty_cache()
    return added / 2**20, method


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    device = get_device()
    B, h, d = 4, 4, 64
    print(f"B={B}  h={h}  d={d}  float32")
    if device.type == "cuda":
        print("memory: peak (cuda)")
    elif device.type == "mps":
        print(
            "memory: sampled current_allocated_memory "
            "(mps, no peak counter)"
        )
    else:
        print("memory: not measured on cpu")

    print("   T   time ms  ratio   mem MiB  ratio  one table MiB")
    previous_time = None
    previous_memory = None
    for T in [256, 512, 1024, 2048]:
        q = torch.randn(B, h, T, d, device=device)
        k = torch.randn(B, h, T, d, device=device)
        v = torch.randn(B, h, T, d, device=device)
        time_ms = time_attention(q, k, v, device)
        memory_mib, _ = measure_memory(q, k, v, device)
        one_table_mib = T * T * 4 / 2**20

        time_ratio = "-"
        if previous_time is not None and previous_time > 0:
            time_ratio = f"x{time_ms / previous_time:.2f}"
        memory_text = "-"
        memory_ratio = "-"
        if memory_mib is not None:
            memory_text = f"{memory_mib:.1f}"
            if previous_memory is not None and previous_memory > 0:
                memory_ratio = f"x{memory_mib / previous_memory:.2f}"

        print(
            f"{T:4d} {time_ms:9.2f} {time_ratio:>6} "
            f"{memory_text:>9} {memory_ratio:>6} {one_table_mib:14.2f}"
        )
        previous_time = time_ms
        previous_memory = memory_mib
        del q, k, v


if __name__ == "__main__":
    main()
