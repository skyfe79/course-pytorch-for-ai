import argparse
import statistics
import time

import torch

from common.device import get_device
from common.seed import set_seed
from s07_gpt.mini_gpt.config import load_tokenizer
from s08_speed.l06_kv_cache import (
    ATOL,
    PROMPT,
    RTOL,
    check_logits,
    decode_step,
    load_model,
    prefill,
)
from s08_speed.speed_lab.bench_train import sync


CHECK_TOKENS = 60
LENGTHS = (25, 50, 100, 150, 200, 250)
QUICK_LENGTHS = (25, 50)
WARMUP = 1
REPEATS = 5


@torch.no_grad()
def check_cache_logits(model, ids, prompt_len):
    model = model.cpu().eval()
    ids = ids.cpu()
    checked_steps = check_logits(model, ids, prompt_len)
    print(
        f"PASS: cached logits match uncached logits | "
        f"checked steps {checked_steps} | rtol={RTOL:g} | atol={ATOL:g}"
    )
    uncached_logits = model(ids)[:, -1]
    logits, cache = prefill(model, ids[:, :prompt_len])
    for position in range(prompt_len, ids.size(1)):
        logits, cache = decode_step(
            model, ids[:, position : position + 1], position, cache
        )
    max_diff = (uncached_logits - logits).abs().max().item()
    print(f"max abs diff: {max_diff:.2e}")


@torch.no_grad()
def generate_uncached(model, prompt_ids, new_tokens):
    ids = prompt_ids
    for _ in range(new_tokens):
        logits = model(ids)[:, -1]
        next_id = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
    return ids


@torch.no_grad()
def generate_with_cache(model, prompt_ids, new_tokens):
    ids = prompt_ids
    logits, cache = prefill(model, prompt_ids)
    for step in range(new_tokens):
        next_id = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
        logits, cache = decode_step(
            model, next_id, prompt_ids.size(1) + step, cache
        )
    return ids


def time_generate(model, prompt_ids, new_tokens, use_cache, device,
                  warmup, repeats):
    generate = generate_with_cache if use_cache else generate_uncached
    for _ in range(warmup):
        generate(model, prompt_ids, new_tokens)
    seconds = []
    for _ in range(repeats):
        sync(device)
        started_at = time.perf_counter()
        generate(model, prompt_ids, new_tokens)
        sync(device)
        seconds.append(time.perf_counter() - started_at)
    return statistics.median(seconds)


def sweep(model, prompt_ids, lengths, device, warmup, repeats):
    assert max(lengths) + prompt_ids.size(1) <= model.config.block_size
    print(
        f"{'new tokens':>10} | {'cached ms':>10} | "
        f"{'uncached ms':>11} | {'uncached / cached':>17}"
    )
    rows = []
    for n in lengths:
        cached_ids = generate_with_cache(model, prompt_ids, n)
        uncached_ids = generate_uncached(model, prompt_ids, n)
        assert torch.equal(cached_ids, uncached_ids)
        cached_ms = 1000 * time_generate(
            model, prompt_ids, n, True, device, warmup, repeats
        )
        uncached_ms = 1000 * time_generate(
            model, prompt_ids, n, False, device, warmup, repeats
        )
        rows.append({
            "new_tokens": n,
            "cached_ms": cached_ms,
            "uncached_ms": uncached_ms,
        })
        print(
            f"{n:>10} | {cached_ms:>10.2f} | {uncached_ms:>11.2f} | "
            f"{uncached_ms / cached_ms:>17.2f}"
        )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    lengths = QUICK_LENGTHS if args.quick else LENGTHS
    repeats = 1 if args.quick else REPEATS
    set_seed(0)
    model, _ = load_model()
    tok = load_tokenizer()
    prompt_ids = torch.tensor([tok.encode(PROMPT)], dtype=torch.long)
    ids = generate_with_cache(model, prompt_ids, CHECK_TOKENS)
    print("cached vs uncached logits (cpu)")
    check_cache_logits(model, ids, prompt_ids.size(1))
    device = get_device()
    model = model.to(device)
    prompt_ids = prompt_ids.to(device)
    print(
        f"prompt {prompt_ids.size(1)} tokens | warmup {WARMUP} | "
        f"repeats {repeats} | greedy"
    )
    return sweep(model, prompt_ids, lengths, device, WARMUP, repeats)


if __name__ == "__main__":
    main()
