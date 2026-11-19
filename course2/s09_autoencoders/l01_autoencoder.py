import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed

config = {
    "seed": 0,
    "train_size": 50000,
    "val_size": 10000,
    "quick_train_size": 5000,
    "quick_val_size": 1000,
    "batch_size": 256,
    "code_dim": 32,
    "hidden": 256,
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


if __name__ == "__main__":
    main()
