import argparse
import time

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch
from s07_gpt.mini_gpt.config import TrainConfig
from s07_gpt.mini_gpt.model import GPT
from s07_gpt.mini_gpt.train import (
    MIN_LR_RATIO,
    WEIGHT_DECAY,
    make_lr_lambda,
    make_optimizer,
)
from s09_app.gpt_app.config import jamo_config, syllable_config, sync
from s09_app.gpt_app.ko_data import load_jamo_streams, load_syllable_streams


def parse_args():
    parser = argparse.ArgumentParser()
    defaults = TrainConfig()
    parser.add_argument(
        "--tokenizer", choices=("syllable", "jamo"), default="syllable"
    )
    parser.add_argument("--max-steps", type=int, default=defaults.max_steps)
    parser.add_argument(
        "--eval-interval", type=int, default=defaults.eval_interval
    )
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.eval_interval < 1:
        parser.error("--eval-interval must be positive")
    args.eval_interval = min(args.eval_interval, args.max_steps)
    return args


def load_data(tokenizer):
    if tokenizer == "syllable":
        train_ids, val_ids, vocab_size = load_syllable_streams()
        config = syllable_config()
    else:
        train_ids, val_ids, vocab_size = load_jamo_streams()
        config = jamo_config()
    print(f"ko_{tokenizer} | vocab size {vocab_size:,}")
    print(f"stream lengths | train {len(train_ids):,} | val {len(val_ids):,}")
    return train_ids, val_ids, config


def build(config, device, max_steps):
    defaults = TrainConfig()
    model = GPT(config).to(device)
    optimizer = make_optimizer(model, defaults.lr, WEIGHT_DECAY)
    warmup = (
        defaults.warmup_steps if max_steps == defaults.max_steps
        else max(1, max_steps // 20)
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(warmup, max_steps, MIN_LR_RATIO)
    )
    return model, optimizer, scheduler


def validation_batches(val_ids, config, batch_size):
    generator = torch.Generator().manual_seed(1)
    return [
        get_batch(val_ids, batch_size, config.block_size, generator)
        for _ in range(8)
    ]


@torch.no_grad()
def evaluate(model, batches, device):
    model.eval()
    total = 0.0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1)
        )
        total += loss.item()
    model.train()
    return total / len(batches)


def train_step(model, optimizer, scheduler, train_ids, config, device,
               batch_size, generator):
    x, y = get_batch(train_ids, batch_size, config.block_size, generator)
    x, y = x.to(device), y.to(device)
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.size(-1)), y.reshape(-1)
    )
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    scheduler.step()
    return loss.item()


def main():
    args = parse_args()
    set_seed(0)
    device = get_device()
    train_ids, val_ids, config = load_data(args.tokenizer)
    batch_size = TrainConfig().batch_size
    model, optimizer, scheduler = build(config, device, args.max_steps)
    generator = torch.Generator().manual_seed(0)
    batches = validation_batches(val_ids, config, batch_size)
    model.train()
    sync(device)
    started_at = interval_at = time.perf_counter()
    total_loss, interval_steps = 0.0, 0
    for step in range(1, args.max_steps + 1):
        total_loss += train_step(
            model, optimizer, scheduler, train_ids, config, device,
            batch_size, generator,
        )
        interval_steps += 1
        if step % args.eval_interval == 0 or step == args.max_steps:
            sync(device)
            seconds = (time.perf_counter() - interval_at) / interval_steps
            val_loss = evaluate(model, batches, device)
            lr = optimizer.param_groups[0]["lr"]
            train_loss = total_loss / interval_steps
            print(
                f"step {step:>5} | train loss {train_loss:.4f}"
                f" | val loss {val_loss:.4f} | lr {lr:.2e}"
                f" | {seconds:.3f} s/step"
            )
            total_loss, interval_steps = 0.0, 0
            sync(device)
            interval_at = time.perf_counter()
    sync(device)
    print(f"elapsed {(time.perf_counter() - started_at) / 60:.2f} min")


if __name__ == "__main__":
    main()
