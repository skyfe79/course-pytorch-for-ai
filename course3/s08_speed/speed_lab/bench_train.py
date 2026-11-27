import argparse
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


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def time_training(model, optimizer, data, config, device, batch_size,
                  steps, warmup, generator, use_autocast=False, dtype=None):
    model.train()
    use_scaler = (
        use_autocast and dtype == torch.float16 and device.type == "cuda"
    )
    scaler = torch.amp.GradScaler("cuda") if use_scaler else None

    def run_step():
        x, y = get_batch(data, batch_size, config.block_size, generator)
        x, y = x.to(device), y.to(device)
        with torch.autocast(
            device_type=device.type, dtype=dtype, enabled=use_autocast
        ):
            logits = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
        optimizer.zero_grad(set_to_none=True)
        if scaler is None:
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        return loss.detach()

    for _ in range(warmup):
        run_step()
    sync(device)
    started_at = time.perf_counter()
    for _ in range(steps):
        last_loss = run_step()
    sync(device)
    seconds = time.perf_counter() - started_at
    tokens = batch_size * config.block_size * steps
    return tokens / seconds, last_loss.item()


def measure(data, config, device, batch_size, steps, warmup, repeats,
            use_autocast=False, dtype=None):
    set_seed(0)
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(0)
    rates = []
    for _ in range(repeats):
        tokens_per_sec, last_loss = time_training(
            model, optimizer, data, config, device, batch_size,
            steps, warmup, generator, use_autocast=use_autocast, dtype=dtype,
        )
        rates.append(tokens_per_sec)
    return statistics.median(rates), last_loss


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
    print(f"{'setting':<22} | {'tokens/s':>12} | {'last loss':>9}")
    for setting, use_autocast in (
        ("FP32", False), (f"autocast ({dtype_name})", True),
    ):
        tokens_per_sec, last_loss = measure(
            data, config, device, BATCH_SIZE, steps, warmup, repeats,
            use_autocast=use_autocast, dtype=dtype,
        )
        print(
            f"{setting:<22} | {tokens_per_sec:>12.2f} | {last_loss:>9.4f}"
        )


if __name__ == "__main__":
    main()
