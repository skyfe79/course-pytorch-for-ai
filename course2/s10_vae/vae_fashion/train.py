import math

import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets
from torchvision.transforms import v2

from s10_vae.vae_fashion.config import (
    BATCH_SIZE,
    EPOCHS,
    LEARNING_RATE,
    QUICK_TRAIN_SIZE,
    QUICK_VAL_SIZE,
    SEED,
    VAL_SIZE,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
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


def main():
    train_loader, val_loader = build_loaders()
    model = VAE()
    optimizer = build_optimizer(model)
    total_steps = EPOCHS * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps)
    print(f"total_steps: {total_steps}")
    sample_steps = (
        ("start", 0),
        ("warmup peak", WARMUP_STEPS - 1),
        ("cosine middle", WARMUP_STEPS + (total_steps - WARMUP_STEPS) // 2),
        ("last", total_steps - 1),
    )
    for label, step in sample_steps:
        lr = LEARNING_RATE * scheduler.lr_lambdas[0](step)
        print(f"{label}: step={step}, lr={lr:.8g}")


if __name__ == "__main__":
    main()
