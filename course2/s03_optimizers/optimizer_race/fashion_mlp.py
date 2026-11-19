import csv
import math
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import save_figure
from common.run_log import save_config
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


def make_logged_step(optimizer, writer):
    step = 0
    writer.writerow(["step", "loss", "acc", "lr"])

    def logged_step(model, batch, device):
        nonlocal step
        loss, metrics = classification_step(model, batch, device)
        if model.training:
            lr = optimizer.param_groups[0]["lr"]
            writer.writerow([step, loss.item(), metrics["acc"], lr])
            step += 1
        return loss, metrics

    return logged_step


def plot_step_history(rows, warmup_steps):
    steps = [int(row["step"]) for row in rows]
    lrs = [float(row["lr"]) for row in rows]
    losses = [float(row["loss"]) for row in rows]
    fig, axes = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    axes[0].plot(steps, lrs)
    axes[0].set_ylabel("lr")
    axes[1].plot(steps, losses)
    axes[1].set_ylabel("loss")
    axes[1].set_xlabel("step")
    for ax in axes:
        ax.axvline(warmup_steps, color="gray", linestyle="--")
    fig.tight_layout()
    return save_figure(fig, "outputs/optimizer_race/fashion_lr_loss.png")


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

    run_dir = Path("runs/optimizer_race_fashion_mlp")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    save_config(run_dir, config)

    steps_path = run_dir / "steps.csv"
    with steps_path.open("w", newline="", encoding="utf-8") as file:
        logged_step = make_logged_step(optimizer, csv.writer(file))
        history = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            logged_step,
            scheduler=scheduler,
            epochs=config["epochs"],
            device=device,
            run_dir=run_dir,
        )

    for row in history:
        print(
            f"epoch={row['epoch']} "
            f"train_loss={row['train_loss']:.4f} "
            f"train_acc={row['train_acc']:.4f} "
            f"val_loss={row['val_loss']:.4f} "
            f"val_acc={row['val_acc']:.4f}"
        )
    print(steps_path)
    print(run_dir / "config.json")
    with steps_path.open(newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    print(f"logged steps: {len(rows)} (expected {total_steps})")
    output_path = plot_step_history(rows, warmup)
    print(output_path)
