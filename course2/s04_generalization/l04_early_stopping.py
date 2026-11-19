import shutil
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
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
    "dropout": 0.5,
    "patience": 5,
}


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


def print_history(history):
    print(f"\n{'epoch':>5} {'train_loss':>10} {'val_loss':>10}")
    for row in history:
        print(
            f"{row['epoch']:>5} {row['train_loss']:>10.4f} "
            f"{row['val_loss']:>10.4f}"
        )


def run_early_stop():
    device = get_device()
    train_subset, val_subset = load_splits()
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"])
    set_seed(config["seed"])
    model = make_model(config["hidden"], config["dropout"]).to(device)
    train_loader = DataLoader(
        train_subset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    run_dir = Path("runs") / "s04_early_stop"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    save_config(run_dir, config)

    history = fit(
        model,
        train_loader,
        val_loader,
        optimizer,
        classification_step,
        epochs=config["epochs"],
        device=device,
        run_dir=run_dir,
        patience=config["patience"],
    )
    print_history(history)
    print(f"epochs run: {len(history)} / {config['epochs']}")


def main():
    run_early_stop()


if __name__ == "__main__":
    main()
