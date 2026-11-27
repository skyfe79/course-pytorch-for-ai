import argparse
import math
import time
from dataclasses import asdict
from pathlib import Path

import torch
import torch.nn.functional as F

from common.device import get_device
from common.run_log import append_log
from common.seed import set_seed
from common.train_loop import fit
from s05_lm.lm_harness.lm_tools import evaluate_bpc, get_batch
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import TrainConfig, make_config
from s07_gpt.mini_gpt.model import GPT


WEIGHT_DECAY = 0.1
MIN_LR_RATIO = 0.1
BEST_PATH = Path("checkpoints/s07_gpt/mini_gpt/gpt_best.pt")
LAST_PATH = Path("checkpoints/resume/s07_gpt/mini_gpt/gpt_last.pt")
RUN_DIR = Path("outputs/s07_gpt/mini_gpt/train_run")


class RandomBatches:
    def __init__(self, data, batch_size, block_size, steps, generator):
        self.data = data
        self.batch_size = batch_size
        self.block_size = block_size
        self.steps = steps
        self.generator = generator

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            yield get_batch(
                self.data, self.batch_size, self.block_size, self.generator
            )


def lm_step_fn(model, batch, device):
    x, y = batch
    x, y = x.to(device), y.to(device)
    logits = model(x)
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)), y.view(-1)
    )
    return loss, {}


def make_optimizer(model, lr, weight_decay):
    decay = [p for _, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for _, p in model.named_parameters() if p.dim() < 2]
    print(
        f"decay: {len(decay)} tensors, "
        f"{sum(p.numel() for p in decay):,} parameters"
    )
    print(
        f"no_decay: {len(no_decay)} tensors, "
        f"{sum(p.numel() for p in no_decay):,} parameters"
    )
    return torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=lr,
    )


def make_lr_lambda(warmup_steps, max_steps, min_ratio):
    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
        progress = min(progress, 1.0)
        return min_ratio + (1 - min_ratio) * 0.5 * (
            1 + math.cos(math.pi * progress)
        )

    return lr_lambda


def print_lr_schedule(lr, lr_lambda, steps):
    for s in steps:
        print(f"step {s:>5} | lr {lr * lr_lambda(s):.2e}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    args = parser.parse_args()
    train_cfg = TrainConfig()
    if args.max_steps is None:
        args.max_steps = train_cfg.max_steps
    if args.eval_interval is None:
        args.eval_interval = train_cfg.eval_interval
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.eval_interval < 1:
        parser.error("--eval-interval must be positive")
    args.eval_interval = min(args.eval_interval, args.max_steps)
    return args


def main():
    args = parse_args()
    log_path = RUN_DIR / "log.csv"
    if log_path.exists():
        log_path.unlink()
    set_seed(0)
    device = get_device()
    _, train, _ = load_stream("en_char", "train")
    _, val, val_chars = load_stream("en_char", "val")
    config = make_config()
    train_cfg = TrainConfig()
    max_steps = args.max_steps
    eval_interval = args.eval_interval
    model = GPT(config).to(device)
    optimizer = make_optimizer(model, train_cfg.lr, WEIGHT_DECAY)
    warmup = (train_cfg.warmup_steps if max_steps == train_cfg.max_steps
              else max(1, max_steps // 20))
    lr_lambda = make_lr_lambda(warmup, max_steps, MIN_LR_RATIO)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    middle = warmup + (max_steps - warmup) // 2
    print_lr_schedule(
        train_cfg.lr, lr_lambda,
        [0, warmup - 1, warmup, middle, max_steps - 1],
    )
    gen = torch.Generator().manual_seed(0)
    val_gen = torch.Generator().manual_seed(1)
    val_batches = [
        get_batch(val, train_cfg.batch_size, config.block_size, val_gen)
        for _ in range(8)
    ]
    V = config.vocab_size
    print(f"ln(V) = ln({V}) = {math.log(V):.4f}")
    first_batch = get_batch(
        train, train_cfg.batch_size, config.block_size, gen
    )
    model.eval()
    with torch.no_grad():
        loss, _ = lm_step_fn(model, first_batch, device)
    print(f"step 0 | loss {loss:.4f}")
    model.train()
    gen.manual_seed(0)
    val_data = val.to(device)
    BEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    LAST_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_bpc = float("inf")
    best_step = 0
    rounds = max_steps // eval_interval
    started_at = time.perf_counter()
    for r in range(rounds):
        history = fit(
            model,
            RandomBatches(
                train, train_cfg.batch_size, config.block_size,
                eval_interval, gen,
            ),
            val_batches, optimizer, lm_step_fn, scheduler=scheduler,
            epochs=1, device=device, max_grad_norm=1.0,
        )
        row = history[-1]
        step = (r + 1) * eval_interval
        bpc = evaluate_bpc(
            model, val_data, config.block_size, val_chars
        )
        print(
            f"step {step:>5} | train loss {row['train_loss']:.4f} "
            f"| val loss {row['val_loss']:.4f} | val bpc {bpc:.4f} "
            f"| lr {row['lr']:.2e}"
        )
        if bpc < best_bpc:
            best_bpc = bpc
            best_step = step
            torch.save(
                {
                    "model": model.state_dict(),
                    "config": asdict(config),
                    "step": step,
                    "val_bpc": bpc,
                },
                BEST_PATH,
            )
            print(f"  saved best (val bpc {bpc:.4f})")
        torch.save(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "step": step,
                "config": asdict(config),
            },
            LAST_PATH,
        )
        append_log(
            RUN_DIR,
            {
                "step": step,
                "train_loss": row["train_loss"],
                "val_loss": row["val_loss"],
                "val_bpc": round(bpc, 4),
                "lr": row["lr"],
            },
        )
    minutes = (time.perf_counter() - started_at) / 60
    print(f"best val bpc {best_bpc:.4f} at step {best_step}")
    print(f"saved path: {BEST_PATH}")
    print(f"elapsed {minutes:.1f} min")


if __name__ == "__main__":
    main()
