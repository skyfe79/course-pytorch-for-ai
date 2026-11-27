import argparse
import gc
import statistics
import time

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import make_config
from s07_gpt.mini_gpt.model import GPT
from s08_speed.l02_autocast import pick_amp_dtype


BATCH_SIZE = 16
STEPS = 10
WARMUP = 3
REPEATS = 3
EFFECTIVE_BATCH = 32
ACCUM_STEPS = (1, 2, 4)


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def read_memory(device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated()
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    return None


def time_training(model, optimizer, data, config, device, batch_size,
                  steps, warmup, generator, use_autocast=False, dtype=None,
                  accum_steps=1):
    micro_batch = batch_size // accum_steps
    model.train()
    use_scaler = (
        use_autocast and dtype == torch.float16 and device.type == "cuda"
    )
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None
    sampled_peak = 0

    def run_step(sample_memory=False):
        nonlocal sampled_peak
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(accum_steps):
            x, y = get_batch(
                data, micro_batch, config.block_size, generator
            )
            x, y = x.to(device), y.to(device)
            with torch.autocast(
                device_type=device.type, dtype=dtype, enabled=use_autocast
            ):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.view(-1, logits.size(-1)), y.view(-1)
                ) / accum_steps
            if sample_memory and device.type == "mps":
                sampled_peak = max(sampled_peak, read_memory(device))
            if scaler is None:
                loss.backward()
            else:
                scaler.scale(loss).backward()
            step_loss = step_loss + loss.detach()
        if scaler is None:
            optimizer.step()
        else:
            scaler.step(optimizer)
            scaler.update()
        return step_loss

    for _ in range(warmup):
        run_step()
    sync(device)
    started_at = time.perf_counter()
    for _ in range(steps):
        last_loss = run_step(sample_memory=True)
    sync(device)
    seconds = time.perf_counter() - started_at
    tokens = batch_size * config.block_size * steps
    memory = sampled_peak if device.type == "mps" else read_memory(device)
    return tokens / seconds, last_loss.item(), memory


def measure(setting, data, config, device, batch_size, steps, warmup,
            repeats, use_autocast=False, dtype=None, accum_steps=1):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    set_seed(0)
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(0)
    rates = []
    memories = []
    for _ in range(repeats):
        tokens_per_sec, last_loss, memory = time_training(
            model, optimizer, data, config, device, batch_size,
            steps, warmup, generator, use_autocast=use_autocast, dtype=dtype,
            accum_steps=accum_steps,
        )
        rates.append(tokens_per_sec)
        if memory is not None:
            memories.append(memory)
    return {
        "setting": setting,
        "tokens_per_sec": statistics.median(rates),
        "memory_mb": max(memories) / 1_000_000 if memories else None,
        "last_loss": last_loss,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    steps = 2 if args.quick else STEPS
    warmup = 1 if args.quick else WARMUP
    repeats = 1 if args.quick else REPEATS
    device = get_device()
    _, data, _ = load_stream("en_char", "train")
    config = make_config()
    print(
        f"length {config.block_size} | batch {BATCH_SIZE} | "
        f"warmup {warmup} | steps {steps} | repeats {repeats}"
    )
    dtype = pick_amp_dtype(device.type)
    dtype_name = str(dtype).removeprefix("torch.")
    rows = []
    print(f"{'setting':<22} | {'tokens/s':>12} | {'last loss':>9}")
    for setting, use_autocast in (
        ("FP32", False), (f"autocast ({dtype_name})", True),
    ):
        row = measure(
            setting, data, config, device, BATCH_SIZE, steps, warmup,
            repeats,
            use_autocast=use_autocast, dtype=dtype,
        )
        rows.append(row)
        print(
            f"{setting:<22} | {row['tokens_per_sec']:>12.2f} | "
            f"{row['last_loss']:>9.4f}"
        )
    memory_label = {
        "mps": "sampled peak MB", "cuda": "peak MB",
    }.get(device.type, "memory MB")
    print(
        f"\nlength {config.block_size} | effective batch {EFFECTIVE_BATCH} | "
        f"warmup {warmup} | steps {steps} | repeats {repeats} | FP32"
    )
    print(
        f"{'accum':>5} | {'micro batch':>11} | {'tokens/s':>12} | "
        f"{memory_label:>15}"
    )
    for accum_steps in ACCUM_STEPS:
        row = measure(
            f"FP32 accum {accum_steps}", data, config, device,
            EFFECTIVE_BATCH, steps, warmup, repeats, accum_steps=accum_steps,
        )
        rows.append(row)
        memory = row["memory_mb"]
        memory_text = "n/a" if memory is None else f"{memory:.2f}"
        print(
            f"{accum_steps:>5} | {EFFECTIVE_BATCH // accum_steps:>11} | "
            f"{row['tokens_per_sec']:>12.2f} | {memory_text:>15}"
        )
    return rows


if __name__ == "__main__":
    main()
