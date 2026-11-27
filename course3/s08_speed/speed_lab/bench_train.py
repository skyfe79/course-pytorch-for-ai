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
                  steps, warmup, generator):
    model.train()

    def run_step():
        x, y = get_batch(data, batch_size, config.block_size, generator)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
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


def measure(data, config, device, batch_size, steps, warmup, repeats):
    set_seed(0)
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    generator = torch.Generator().manual_seed(0)
    rates = []
    for _ in range(repeats):
        tokens_per_sec, last_loss = time_training(
            model, optimizer, data, config, device, batch_size,
            steps, warmup, generator,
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
    tokens_per_sec, _ = measure(
        data, config, device, BATCH_SIZE, steps, warmup, repeats,
    )
    print(f"FP32 | tokens/s {tokens_per_sec:.2f}")


if __name__ == "__main__":
    main()
