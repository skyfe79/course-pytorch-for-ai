import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import plot_run, save_figure
from common.run_log import save_config
from common.seed import set_seed
from common.train_loop import classification_step, fit

config = {
    "seed": 0,
    "train_size": 1000,
    "val_size": 2000,
    "batch_size": 128,
    "epochs": 60,
    "lr": 0.003,
    "optimizer": "Adam",
    "hidden": 512,
    "dropout_rates": {"no_dropout": 0.0, "dropout": 0.5},
}


def show_modes():
    set_seed(config["seed"])
    x = torch.ones(1, 8)
    drop = nn.Dropout(p=0.5)
    drop.train()
    print(f"train mode: drop.training={drop.training}")
    for call in range(1, 4):
        print(f"call {call}: {drop(x)}")
    drop.eval()
    print(f"eval mode: drop.training={drop.training}")
    for call in range(1, 3):
        print(f"call {call}: {drop(x)}")


def make_model(hidden, p):
    layers = [
        nn.Flatten(),
        nn.Linear(784, hidden),
        nn.ReLU(),
    ]
    if p > 0:
        layers.append(nn.Dropout(p))
    layers.append(nn.Linear(hidden, 10))
    return nn.Sequential(*layers)


def load_splits():
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    train_set = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    generator = torch.Generator().manual_seed(config["seed"])
    indices = torch.randperm(len(train_set), generator=generator).tolist()
    val_end = config["val_size"]
    train_end = val_end + config["train_size"]
    val_subset = Subset(train_set, indices[:val_end])
    train_subset = Subset(train_set, indices[val_end:train_end])
    return train_subset, val_subset


def eval_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.inference_mode():
        for batch in loader:
            loss, _ = classification_step(model, batch, device)
            n = batch[0].shape[0]
            total_loss += loss.item() * n
            count += n
    return total_loss / count


def print_history(name, history):
    print(f"\n{name}")
    print(f"{'epoch':>5} {'train_loss':>10} {'val_loss':>10} {'gap':>10}")
    for row in history:
        if row["epoch"] == 1 or row["epoch"] % 10 == 0:
            gap = row["val_loss"] - row["train_loss"]
            print(
                f"{row['epoch']:>5} {row['train_loss']:>10.4f} "
                f"{row['val_loss']:>10.4f} {gap:>10.4f}"
            )


def run_comparison():
    device = get_device()
    train_subset, val_subset = load_splits()
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"])
    train_eval_loader = DataLoader(
        train_subset, batch_size=config["batch_size"]
    )
    results = []
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (name, p) in zip(axes, config["dropout_rates"].items()):
        set_seed(config["seed"])
        model = make_model(config["hidden"], p).to(device)
        train_loader = DataLoader(
            train_subset,
            batch_size=config["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(config["seed"]),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        run_dir = Path("runs") / f"s04_{name}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        save_config(run_dir, {**config, "name": name, "p": p})

        history = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            classification_step,
            epochs=config["epochs"],
            device=device,
            run_dir=run_dir,
        )
        print_history(name, history)
        row = history[-1]
        results.append({
            "name": name,
            "train_loss": row["train_loss"],
            "train_loss_eval": eval_loss(model, train_eval_loader, device),
            "val_loss": row["val_loss"],
            "gap": row["val_loss"] - row["train_loss"],
        })
        plot_run(run_dir, ax=ax)
        ax.set_title("no dropout" if p == 0 else f"dropout p={p}")
        ax.set_xticks([1, 10, 20, 30, 40, 50, config["epochs"]])

    print("\nfinal summary")
    print(
        f"{'name':>12} {'train_loss':>10} {'train_loss_eval':>15} "
        f"{'val_loss':>10} {'gap':>10}"
    )
    for row in results:
        print(
            f"{row['name']:>12} {row['train_loss']:>10.4f} "
            f"{row['train_loss_eval']:>15.4f} "
            f"{row['val_loss']:>10.4f} {row['gap']:>10.4f}"
        )

    axes[0].set_ylabel("loss")
    fig.tight_layout()
    output_path = save_figure(
        fig, Path("outputs") / "s04_generalization" / "dropout.png"
    )
    print(output_path)


def main():
    show_modes()
    run_comparison()


if __name__ == "__main__":
    main()
