import argparse
import dataclasses
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from common.device import get_device
from common.run_log import save_config
from common.seed import set_seed
from common.train_loop import fit
from s07_cifar10.cifar_classifier.config import Config, full_config
from s07_cifar10.cifar_classifier.data import make_loaders
from s07_cifar10.cifar_classifier.model import build_model


def build_optimizer(model: nn.Module, cfg: Config) -> torch.optim.Optimizer:
    if cfg.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
    if cfg.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay,
        )
    raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


def warmup_cosine(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def build_scheduler(
    optimizer: torch.optim.Optimizer, cfg: Config, steps_per_epoch: int,
) -> torch.optim.lr_scheduler.LambdaLR | None:
    if not cfg.use_schedule:
        return None
    total_steps = cfg.epochs * steps_per_epoch
    if cfg.warmup_steps >= total_steps:
        raise ValueError("warmup_steps must be less than total_steps")
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, cfg.warmup_steps, total_steps),
    )


def preview_schedule(cfg: Config, steps_per_epoch: int) -> None:
    optimizer = build_optimizer(nn.Linear(1, 1), cfg)
    scheduler = build_scheduler(optimizer, cfg, steps_per_epoch)
    total_steps = cfg.epochs * steps_per_epoch
    lrs = []
    for _ in range(total_steps):
        lrs.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
    peak_step = max(range(total_steps), key=lrs.__getitem__) + 1
    print(
        f"Total steps: {total_steps} "
        f"({cfg.epochs} epochs x {steps_per_epoch} steps per epoch)"
    )
    print(f"First 3 step lrs: {', '.join(f'{lr:.6g}' for lr in lrs[:3])}")
    print(f"Peak lr: {lrs[peak_step - 1]:.6g} at step {peak_step}")
    print(f"Last step lr: {lrs[-1]:.6g}")
    print(f"First step lr > 0: {lrs[0] > 0}")


def classification_step_fn(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    device: torch.device | str,
) -> tuple[torch.Tensor, dict[str, float]]:
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    acc = (logits.argmax(dim=1) == labels).float().mean().item()
    return loss, {"acc": acc}


def run_dir_for(run_name: str) -> Path:
    return Path("runs") / "cifar_classifier" / run_name


def train(cfg: Config) -> list[dict]:
    set_seed(cfg.seed)
    device = get_device()
    train_loader, val_loader, _, _ = make_loaders(cfg)
    model = build_model(cfg).to(device)
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, len(train_loader))
    print(f"Run: {cfg.run_name}")
    print(
        f"Optimizer: {cfg.optimizer}  "
        f"Scheduler: {'warmup + cosine' if scheduler is not None else 'off'}"
    )
    run_dir = run_dir_for(cfg.run_name)
    log_path = run_dir / "log.csv"
    log_path.unlink(missing_ok=True)
    save_config(run_dir, dataclasses.asdict(cfg))
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        scheduler=scheduler,
        step_fn=classification_step_fn,
        epochs=cfg.epochs,
        device=device,
        run_dir=run_dir,
        patience=cfg.patience,
    )
    torch.save(model.state_dict(), run_dir / "model.pt")
    return history


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config", choices=("baseline", "full"), default="baseline",
    )
    parser.add_argument("--subset", type=int, default=Config().subset)
    parser.add_argument("--epochs", type=int, default=Config().epochs)
    parser.add_argument("--preview-lr", action="store_true")
    parser.add_argument("--patience", type=int)
    args = parser.parse_args()
    if args.subset is not None and args.subset < 0:
        parser.error("--subset must be non-negative; use 0 for the full split")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.patience is not None and args.patience <= 0:
        parser.error("--patience must be positive")
    config_fn = full_config if args.config == "full" else Config
    cfg = config_fn(subset=args.subset or None, epochs=args.epochs)
    if args.patience is not None:
        cfg = dataclasses.replace(cfg, patience=args.patience)
    if args.preview_lr:
        train_loader, _, _, _ = make_loaders(cfg)
        preview_schedule(cfg, len(train_loader))
        return
    history = train(cfg)
    for row in history:
        print(
            f"epoch {row['epoch']}  train_loss {row['train_loss']:.4f}  "
            f"val_loss {row['val_loss']:.4f}  val_acc {row['val_acc']:.4f}"
        )
    best_row = min(history, key=lambda row: row["val_loss"])
    print(
        f"Best epoch: {best_row['epoch']} "
        f"(val_loss {best_row['val_loss']:.4f})"
    )
    print(f"Epochs run: {len(history)} / {cfg.epochs}")
    baseline_log = run_dir_for("baseline") / "log.csv"
    full_log = run_dir_for("full") / "log.csv"
    print(f"Baseline log: {baseline_log} (exists: {baseline_log.exists()})")
    print(f"Full log: {full_log}")
    print(f"Config: {run_dir_for(cfg.run_name) / 'config.json'}")


if __name__ == "__main__":
    main()
