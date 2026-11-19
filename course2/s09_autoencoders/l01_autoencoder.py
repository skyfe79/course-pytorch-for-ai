import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import save_figure
from common.seed import set_seed
from common.train_loop import fit

config = {
    "seed": 0,
    "train_size": 50000,
    "val_size": 10000,
    "quick_train_size": 5000,
    "quick_val_size": 1000,
    "batch_size": 256,
    "code_dim": 32,
    "hidden": 256,
    "lr": 1e-3,
    "epochs": 10,
    "output_dir": Path("outputs") / "s09_autoencoders",
}


class AutoEncoder(nn.Module):
    def __init__(self, code_dim=32, hidden=256):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(),
            nn.Linear(784, hidden),
            nn.ReLU(),
            nn.Linear(hidden, code_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(code_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 784),
            nn.Sigmoid(),
            nn.Unflatten(1, (1, 28, 28)),
        )

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)

    def forward(self, x):
        return self.decode(self.encode(x))


def load_splits(quick=False):
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    dataset = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    generator = torch.Generator().manual_seed(config["seed"])
    indices = torch.randperm(len(dataset), generator=generator).tolist()
    train_size = (
        config["quick_train_size"] if quick else config["train_size"]
    )
    val_size = config["quick_val_size"] if quick else config["val_size"]
    train_start = config["val_size"]
    train_set = Subset(dataset, indices[train_start:train_start + train_size])
    val_set = Subset(dataset, indices[:val_size])
    return train_set, val_set


def ae_step(model, batch, device):
    x, _ = batch
    x = x.to(device)
    x_hat = model(x)
    loss = F.mse_loss(x_hat, x)
    return loss, {}


def train_autoencoder(code_dim, train_set, val_set, device, epochs):
    set_seed(config["seed"])
    model = AutoEncoder(code_dim, config["hidden"]).to(device)
    train_loader = DataLoader(
        train_set,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    history = fit(
        model, train_loader, val_loader, optimizer, ae_step,
        epochs=epochs, device=device,
    )
    return model, history


def plot_reconstructions(model, images, device, path):
    images = images[:8]
    model.eval()
    with torch.inference_mode():
        reconstructions = model(images.to(device)).cpu()
    fig, axes = plt.subplots(2, 8, figsize=(12, 3))
    for column in range(8):
        axes[0, column].imshow(
            images[column, 0].cpu(), cmap="gray", vmin=0, vmax=1
        )
        axes[1, column].imshow(
            reconstructions[column, 0], cmap="gray", vmin=0, vmax=1
        )
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("Input")
    axes[1, 0].set_ylabel("Autoencoder")
    fig.tight_layout()
    print(save_figure(fig, path))


def plot_learning_curves(history, path):
    fig, ax = plt.subplots(figsize=(6, 4))
    epochs = [row["epoch"] for row in history]
    for key in ("train_loss", "val_loss"):
        ax.plot(epochs, [row[key] for row in history], marker="o", label=key)
    ax.set_xticks(epochs)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Reconstruction MSE per pixel")
    ax.legend()
    fig.tight_layout()
    print(save_figure(fig, path))







def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    set_seed(config["seed"])
    device = get_device()
    train_set, val_set = load_splits(quick=args.quick)
    train_loader = DataLoader(
        train_set,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    images, _ = next(iter(train_loader))
    model = AutoEncoder(config["code_dim"], config["hidden"]).to(device)
    model.eval()
    with torch.inference_mode():
        code = model.encode(images.to(device))
        reconstruction = model.decode(code)
    print(f"code: {code.shape}")
    print(f"reconstruction: {reconstruction.shape}")
    print(f"compression ratio: {784 / config['code_dim']:.1f}:1")

    epochs = 1 if args.quick else config["epochs"]
    model, history = train_autoencoder(
        config["code_dim"], train_set, val_set, device, epochs
    )
    print("epoch  train_loss  val_loss")
    for row in history:
        print(
            f"{row['epoch']:>5}  {row['train_loss']:>10.4f}  "
            f"{row['val_loss']:>8.4f}"
        )
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])
    val_images, _ = next(iter(val_loader))
    plot_reconstructions(
        model, val_images, device, config["output_dir"] / "reconstructions.png"
    )
    plot_learning_curves(history, config["output_dir"] / "ae_curves.png")



if __name__ == "__main__":
    main()
