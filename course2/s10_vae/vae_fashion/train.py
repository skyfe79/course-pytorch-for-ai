import math
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed
from common.train_loop import fit
from s10_vae.vae_fashion.config import (
    BATCH_SIZE,
    BETA,
    CHECKPOINT_PATH,
    LEARNING_RATE,
    MAX_GRAD_NORM,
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


def main():
    set_seed(SEED)
    device = get_device()
    train_loader, val_loader = build_loaders(quick=True)
    model = VAE().to(device)
    optimizer = build_optimizer(model)
    epochs = 1
    total_steps = epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps)
    history = train_vae(
        model, train_loader, val_loader, optimizer, scheduler, epochs,
        device, Path("runs") / "vae_fashion",
    )
    print(f"mean train grad_norm: {history[0]['train_grad_norm']:.4f}")
    best_row = min(history, key=lambda row: row["val_loss"])
    print(
        f"selected epoch: {best_row['epoch']} "
        f"val_loss: {best_row['val_loss']:.4f}"
    )
    print(f"saved checkpoint: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
