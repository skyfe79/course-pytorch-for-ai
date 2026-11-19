import math

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed
from common.train_loop import classification_step, fit
from s03_optimizers.optimizer_race.optimizers import AdamW


config = {
    "seed": 0,
    "lr": 1e-3,
    "weight_decay": 0.01,
    "epochs": 5,
    "batch_size": 256,
    "warmup_steps": 100,
    "model": "MLP(784-256-10)",
}


def warmup_cosine(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


if __name__ == "__main__":
    set_seed(config["seed"])
    device = get_device()

    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    train_set = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    val_set = datasets.FashionMNIST(
        root="data", train=False, download=False, transform=transform
    )
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True
    )
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])

    model = nn.Sequential(
        nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)
    ).to(device)
    total_steps = config["epochs"] * len(train_loader)
    warmup = config["warmup_steps"]
    optimizer = AdamW(
        model.parameters(), lr=config["lr"], weight_decay=config["weight_decay"]
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, warmup, total_steps)
    )

    history = fit(
        model,
        train_loader,
        val_loader,
        optimizer,
        classification_step,
        scheduler=scheduler,
        epochs=config["epochs"],
        device=device,
    )
