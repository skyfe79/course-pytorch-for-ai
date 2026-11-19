import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset, TensorDataset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed
from common.train_loop import fit
from s09_autoencoders.denoising_ae.model import DenoisingAE
from s09_autoencoders.denoising_ae.noise import (
    NOISE_STRENGTH,
    add_noise,
    make_val_noisy,
)

config = {
    "seed": 0,
    "train_size": 50000,
    "val_size": 10000,
    "quick_train_size": 5000,
    "quick_val_size": 1000,
    "batch_size": 128,
    "lr": 1e-3,
    "epochs": 10,
    "quick_epochs": 2,
    "checkpoint": Path("checkpoints") / "denoising_ae" / "model.pt",
}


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


class NoisyDataset(Dataset):
    def __init__(self, dataset, strength):
        self.dataset = dataset
        self.strength = strength

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, _ = self.dataset[index]
        return add_noise(image, self.strength), image


def make_loaders(quick=False):
    train_set, val_set = load_splits(quick=quick)
    train_loader = DataLoader(
        NoisyDataset(train_set, NOISE_STRENGTH),
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    clean_loader = DataLoader(val_set, batch_size=config["batch_size"])
    clean = torch.cat([images for images, _ in clean_loader])
    noisy = make_val_noisy(clean, NOISE_STRENGTH)
    val_loader = DataLoader(
        TensorDataset(noisy, clean), batch_size=config["batch_size"]
    )
    return train_loader, val_loader


def denoise_step(model, batch, device):
    noisy, clean = batch
    noisy, clean = noisy.to(device), clean.to(device)
    recon = model(noisy)
    loss = F.mse_loss(recon, clean)
    return loss, {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    set_seed(config["seed"])
    device = get_device()
    train_loader, val_loader = make_loaders(quick=args.quick)
    model = DenoisingAE().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    epochs = config["quick_epochs"] if args.quick else config["epochs"]
    history = fit(
        model, train_loader, val_loader, optimizer, denoise_step,
        epochs=epochs, device=device,
    )
    print("epoch  train_loss  val_loss")
    for row in history:
        print(
            f"{row['epoch']:>5}  {row['train_loss']:>10.4f}  "
            f"{row['val_loss']:>8.4f}"
        )
    path = config["checkpoint"]
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"saved: {path}")


if __name__ == "__main__":
    main()
