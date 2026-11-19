import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import plot_run, save_figure
from common.seed import set_seed
from common.train_loop import fit
from s10_vae.vae_fashion.config import (
    BATCH_SIZE,
    BETA,
    CHECKPOINT_PATH,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    QUICK_EPOCHS,
    QUICK_TRAIN_SIZE,
    QUICK_VAL_SIZE,
    SEED,
    VAL_SIZE,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from s10_vae.vae_fashion.loss import make_vae_step_fn
from s10_vae.vae_fashion.model import VAE


def build_loaders(quick=False):
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    dataset = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    train_set, val_set = random_split(
        dataset,
        [len(dataset) - VAL_SIZE, VAL_SIZE],
        generator=torch.Generator().manual_seed(SEED),
    )
    if quick:
        train_set = Subset(train_set, range(QUICK_TRAIN_SIZE))
        val_set = Subset(val_set, range(QUICK_VAL_SIZE))
    train_loader = DataLoader(
        train_set,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE)
    return train_loader, val_loader


def warmup_cosine(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def build_optimizer(model):
    return torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )


def build_scheduler(optimizer, total_steps):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: warmup_cosine(step, WARMUP_STEPS, total_steps),
    )


def train_vae(
    model, train_loader, val_loader, optimizer, scheduler, epochs, device,
    run_dir,
):
    run_dir = Path(run_dir)
    (run_dir / "log.csv").unlink(missing_ok=True)
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        step_fn=make_vae_step_fn(BETA),
        scheduler=scheduler,
        epochs=epochs,
        device=device,
        run_dir=run_dir,
        max_grad_norm=MAX_GRAD_NORM,
        monitor="val_loss",
        patience=epochs,
    )
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    return history


def plot_curves(run_dir, out_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    panels = (
        ("Loss", ("train_loss", "val_loss")),
        ("Reconstruction", ("train_recon", "val_recon")),
        ("KL divergence", ("train_kl", "val_kl")),
    )
    for ax, (title, keys) in zip(axes, panels):
        plot_run(Path(run_dir), keys=keys, ax=ax)
        for line in ax.get_lines():
            line.set_marker("o")
        ax.legend()
        ax.set_title(title)
        ax.set_ylabel("per-sample mean")
    fig.tight_layout()
    return save_figure(fig, out_path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    set_seed(SEED)
    device = get_device()
    train_loader, val_loader = build_loaders(quick=args.quick)
    model = VAE().to(device)
    optimizer = build_optimizer(model)
    epochs = 1 if args.quick else QUICK_EPOCHS
    total_steps = epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps)
    run_dir = Path("runs") / "vae_fashion"
    history = train_vae(
        model, train_loader, val_loader, optimizer, scheduler, epochs,
        device, run_dir,
    )
    print("epoch  train_loss  val_loss  val_recon  val_kl  grad_norm")
    for row in history:
        print(
            f"{row['epoch']:>5}  {row['train_loss']:>10.4f}  "
            f"{row['val_loss']:>8.4f}  {row['val_recon']:>9.4f}  "
            f"{row['val_kl']:>6.4f}  {row['train_grad_norm']:>9.4f}"
        )
    best_row = min(history, key=lambda row: row["val_loss"])
    print(
        f"selected epoch: {best_row['epoch']} "
        f"val_loss: {best_row['val_loss']:.4f}"
    )
    print(f"saved checkpoint: {CHECKPOINT_PATH}")
    figure_path = plot_curves(
        run_dir, Path("outputs") / "vae_fashion" / "vae_curves.png"
    )
    print(f"saved figure: {figure_path}")


if __name__ == "__main__":
    main()
