import torch

from s07_gpt.mini_gpt.config import make_config
from s07_gpt.mini_gpt.model import GPT, count_params


MIB = 1024 ** 2


def passes_without_cache(T):
    return sum(t for t in range(1, T + 1))


def passes_with_cache(T):
    return T


def cache_bytes(layers, T, d, bytes_per_value, batch=1):
    return 2 * layers * T * d * bytes_per_value * batch


def to_mib(n):
    return n / MIB


def count_table(lengths):
    print(
        f"{'T':>4} {'without cache':>14} {'T(T+1)/2':>12} "
        f"{'same':>6} {'with cache':>12} {'ratio':>8}"
    )
    for T in lengths:
        without = passes_without_cache(T)
        formula = T * (T + 1) // 2
        with_cache = passes_with_cache(T)
        same = without == formula
        print(
            f"{T:4,d} {without:14,d} {formula:12,d} "
            f"{str(same):>6} {with_cache:12,d} "
            f"{without / with_cache:8.1f}"
        )


def memory_table(config):
    layers = config.n_layers
    d = config.d_model
    T = config.block_size
    print(f"layers {layers} | T {T} | d {d}")
    print(f"{'dtype':>10} {'batch':>6} {'bytes':>14} {'MiB':>10}")
    sizes = {}
    for batch in (1, 32):
        for dtype in (torch.float32, torch.float16):
            bytes_per_value = torch.tensor([], dtype=dtype).element_size()
            n_bytes = cache_bytes(layers, T, d, bytes_per_value, batch)
            sizes[dtype, batch] = n_bytes
            name = str(dtype).removeprefix("torch.")
            print(
                f"{name:>10} {batch:6,d} {n_bytes:14,d} "
                f"{to_mib(n_bytes):10.3f}"
            )
    return sizes[torch.float32, 1], sizes[torch.float32, 32]


def weight_bytes(config):
    model = GPT(config)
    params = count_params(model)
    n_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    print(
        f"parameters {params:,} | weights {n_bytes:,} bytes "
        f"({to_mib(n_bytes):.3f} MiB, float32)"
    )
    return n_bytes


def main():
    config = make_config()
    lengths = [32, 64, 128, 256]
    print("token passes to generate T tokens from one token")
    count_table(lengths)
    print("\nKV cache memory for the course config")
    cache_one, cache_batch = memory_table(config)
    print("\nmodel weights")
    weights = weight_bytes(config)
    print(
        f"cache / weights (float32, batch 1): {cache_one / weights:.2f}"
    )
    print(
        f"cache / weights (float32, batch 32): {cache_batch / weights:.2f}"
    )
    assert passes_without_cache(256) == 32_896
    assert cache_bytes(6, 256, 192, 4) == 2_359_296


if __name__ == "__main__":
    main()
