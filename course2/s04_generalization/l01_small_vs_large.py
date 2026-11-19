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
    "hidden_sizes": {"small": 2, "large": 512},
}


def make_model(hidden):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 10),
    )


def main():
    device = get_device()
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    train_set = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    generator = torch.Generator().manual_seed(config["seed"])
    indices = torch.randperm(len(train_set), generator=generator).tolist()
    train_end = config["train_size"]
    val_end = train_end + config["val_size"]
    train_subset = Subset(train_set, indices[:train_end])
    val_subset = Subset(train_set, indices[train_end:val_end])
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"])

    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, (name, hidden) in zip(axes, config["hidden_sizes"].items()):
        set_seed(config["seed"])
        model = make_model(hidden).to(device)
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
        save_config(run_dir, {**config, "name": name, "hidden": hidden})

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
        for row in history:
            print(
                f"{name} epoch {row['epoch']}: "
                f"train_loss={row['train_loss']:.4f}, "
                f"val_loss={row['val_loss']:.4f}"
            )
        plot_run(run_dir, ax=ax)
        ax.set_title(f"{name} (hidden={hidden})")
        ax.set_xticks([1, 10, 20, 30, 40, 50, config["epochs"]])

    axes[0].set_ylabel("loss")
    fig.tight_layout()
    output_path = save_figure(
        fig, Path("outputs") / "s04_generalization" / "small_vs_large.png"
    )
    print(output_path)


if __name__ == "__main__":
    main()
