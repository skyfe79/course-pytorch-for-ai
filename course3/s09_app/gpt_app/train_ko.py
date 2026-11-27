import argparse
import math
import random
import time
from dataclasses import asdict
from pathlib import Path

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
from s08_speed.l02_autocast import pick_amp_dtype
from s08_speed.l04_resume import device_rng_state, set_device_rng_state
from s09_app.gpt_app.config import jamo_config, syllable_config, sync
from s09_app.gpt_app.ko_data import load_jamo_streams, load_syllable_streams


LOSS_TOL = 0.05


def best_path(name):
    return Path(f"checkpoints/s09_app/gpt_app/{name}_best.pt")


def resume_path(name):
    return Path(f"checkpoints/resume/s09_app/gpt_app/{name}_last.pt")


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
    parser.add_argument(
        "--precision", choices=("auto", "fp32", "autocast"), default="auto"
    )
    parser.add_argument(
        "--micro-batch", type=int, default=defaults.batch_size
    )
    parser.add_argument("--effective-batch", type=int, default=64)
    parser.add_argument("--stop-at", type=int)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.eval_interval < 1:
        parser.error("--eval-interval must be positive")
    if args.micro_batch < 1:
        parser.error("--micro-batch must be positive")
    if (
        args.effective_batch < args.micro_batch
        or args.effective_batch % args.micro_batch != 0
    ):
        parser.error(
            "--effective-batch must be a positive micro-batch multiple"
        )
    if args.stop_at is not None and not 1 <= args.stop_at <= args.max_steps:
        parser.error("--stop-at must be between 1 and --max-steps")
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


def make_scaler(device, use_autocast):
    enabled = (
        use_autocast and device.type == "cuda"
        and pick_amp_dtype(device.type) == torch.float16
    )
    return torch.amp.GradScaler("cuda", enabled=enabled)


@torch.no_grad()
def evaluate(model, batches, device, use_autocast):
    model.eval()
    total = 0.0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        with torch.autocast(
            device.type, dtype=pick_amp_dtype(device.type),
            enabled=use_autocast,
        ):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            )
        total += loss.item()
    model.train()
    return total / len(batches)


def train_step(model, optimizer, scheduler, train_ids, config, device,
               batch_size, generator, use_autocast, scaler, accum):
    total = 0.0
    for _ in range(accum):
        x, y = get_batch(train_ids, batch_size, config.block_size, generator)
        x, y = x.to(device), y.to(device)
        with torch.autocast(
            device.type, dtype=pick_amp_dtype(device.type),
            enabled=use_autocast,
        ):
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1)
            ) / accum
        scaler.scale(loss).backward()
        total += loss.item()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()
    optimizer.zero_grad(set_to_none=True)
    return total


def measure(precision, train_ids, config, device, batch_size, max_steps,
            accum, steps=5):
    set_seed(0)
    model, optimizer, scheduler = build(config, device, max_steps)
    generator = torch.Generator().manual_seed(0)
    use_autocast = precision == "autocast"
    scaler = make_scaler(device, use_autocast)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for _ in range(3):
        train_step(
            model, optimizer, scheduler, train_ids, config, device,
            batch_size, generator, use_autocast, scaler, accum,
        )
    sync(device)
    started_at = time.perf_counter()
    total = 0.0
    for _ in range(steps):
        total += train_step(
            model, optimizer, scheduler, train_ids, config, device,
            batch_size, generator, use_autocast, scaler, accum,
        )
    sync(device)
    return (time.perf_counter() - started_at) / steps, total / steps


def choose_precision(args, train_ids, config, device, batch_size, accum):
    if args.precision != "auto":
        return args.precision == "autocast"
    results = {}
    for precision in ("fp32", "autocast"):
        print(f"measuring {precision}: 3 warmup + 5 timed steps")
        results[precision] = measure(
            precision, train_ids, config, device, batch_size, args.max_steps,
            accum,
        )
    print(f"{'run':<10} | {'s/step':>8} | {'loss':>8}")
    for precision, (seconds, loss) in results.items():
        print(f"{precision:<10} | {seconds:>8.3f} | {loss:>8.4f}")
    fp32_seconds, fp32_loss = results["fp32"]
    amp_seconds, amp_loss = results["autocast"]
    use_autocast = (
        amp_seconds < fp32_seconds and math.isfinite(amp_loss)
        and math.isfinite(fp32_loss) and abs(amp_loss - fp32_loss) <= LOSS_TOL
    )
    print(
        "use autocast: True" if use_autocast
        else "use autocast: False -> keep FP32"
    )
    return use_autocast


def save_best(name, model, config, step, val_loss):
    path = best_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(), "config": asdict(config),
            "tokenizer": name, "step": step, "val_loss": val_loss,
        },
        path,
    )
    print(f"  saved best (val loss {val_loss:.4f})")


def save_resume(name, model, optimizer, scheduler, scaler, step, position,
                generator, device, use_autocast, max_steps, best_val_loss):
    path = resume_path(name)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "step": step,
            "position": position,
            "data_rng": generator.get_state(),
            "python_rng": random.getstate(),
            "torch_rng": torch.get_rng_state(),
            "device_rng": device_rng_state(device),
            "use_autocast": use_autocast,
            "max_steps": max_steps,
            "best_val_loss": best_val_loss,
            "tokenizer": name,
        },
        path,
    )


def restore(state, model, optimizer, scheduler, scaler, generator, device):
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    scaler.load_state_dict(state["scaler"])
    generator.set_state(state["data_rng"])
    rng = state["python_rng"]
    random.setstate((rng[0], tuple(rng[1]), rng[2]))
    torch.set_rng_state(state["torch_rng"])
    set_device_rng_state(device, state["device_rng"])
    model.train()
    step, position = state["step"], state["position"]
    lr = optimizer.param_groups[0]["lr"]
    print(f"resumed at step {step} | position {position} | lr {lr:.2e}")
    return step, position, state["best_val_loss"]


def main():
    args = parse_args()
    set_seed(0)
    device = get_device()
    name = f"ko_{args.tokenizer}"
    path = resume_path(name)
    if args.fresh:
        path.unlink(missing_ok=True)
    state = None
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["max_steps"] != args.max_steps or state["tokenizer"] != name:
            print("resume max_steps or tokenizer differs; rerun with --fresh")
            return
    train_ids, val_ids, config = load_data(args.tokenizer)
    batch_size = args.micro_batch
    accum = args.effective_batch // batch_size
    print(
        f"micro batch {batch_size} x accum {accum}"
        f" = effective batch {args.effective_batch}"
    )
    if state is None:
        use_autocast = choose_precision(
            args, train_ids, config, device, batch_size, accum
        )
    else:
        use_autocast = state["use_autocast"]
    set_seed(0)
    model, optimizer, scheduler = build(config, device, args.max_steps)
    scaler = make_scaler(device, use_autocast)
    precision = str(pick_amp_dtype(device.type)) if use_autocast else "FP32"
    print(f"training precision: {precision}")
    generator = torch.Generator().manual_seed(0)
    batches = validation_batches(val_ids, config, batch_size)
    step, position, best_val_loss = 0, 0, float("inf")
    if state is not None:
        step, position, best_val_loss = restore(
            state, model, optimizer, scheduler, scaler, generator, device
        )
        del state
    model.train()
    optimizer.zero_grad(set_to_none=True)
    sync(device)
    started_at = interval_at = time.perf_counter()
    total_loss, interval_steps = 0.0, 0
    for step in range(step + 1, args.max_steps + 1):
        total_loss += train_step(
            model, optimizer, scheduler, train_ids, config, device,
            batch_size, generator, use_autocast, scaler, accum,
        )
        position += accum
        interval_steps += 1
        if (
            step % args.eval_interval == 0 or step == args.max_steps
            or step == args.stop_at
        ):
            sync(device)
            seconds = (time.perf_counter() - interval_at) / interval_steps
            val_loss = evaluate(model, batches, device, use_autocast)
            lr = optimizer.param_groups[0]["lr"]
            train_loss = total_loss / interval_steps
            print(
                f"step {step:>5} | train loss {train_loss:.4f}"
                f" | val loss {val_loss:.4f} | lr {lr:.2e}"
                f" | {seconds:.3f} s/step"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_best(name, model, config, step, val_loss)
            save_resume(
                name, model, optimizer, scheduler, scaler, step, position,
                generator, device, use_autocast, args.max_steps,
                best_val_loss,
            )
            if step == args.stop_at:
                print(f"step {step} | position {position}")
                print(f"stopped at step {step} (simulated interruption)")
                sync(device)
                minutes = (time.perf_counter() - started_at) / 60
                print(f"elapsed {minutes:.2f} min")
                return
            total_loss, interval_steps = 0.0, 0
            sync(device)
            interval_at = time.perf_counter()
    sync(device)
    print(f"step {args.max_steps} | position {position}")
    print(f"elapsed {(time.perf_counter() - started_at) / 60:.2f} min")


if __name__ == "__main__":
    main()
