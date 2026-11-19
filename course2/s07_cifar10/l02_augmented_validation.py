import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed
from common.train_loop import classification_step, fit

config = {
    "seed": 0,
    "lr": 1e-3,
    "epochs": 2,
    "batch_size": 128,
    "trials": 3,
}

train_tf = v2.Compose([
    v2.RandomCrop(32, padding=4),
    v2.RandomHorizontalFlip(),
    v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])
eval_tf = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])


def build_cnn() -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(3, 16, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1),
        nn.ReLU(),
        nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(32 * 8 * 8, 10),
    )


def accuracy(model, loader, device) -> float:
    model.eval()
    correct = 0
    total = 0
    with torch.inference_mode():
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            predictions = model(images).argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)
    return correct / total


def train(quick: bool = False) -> None:
    set_seed(config["seed"])
    device = get_device()
    train_set = datasets.CIFAR10(
        root="data", train=True, download=False, transform=train_tf,
    )
    val_clean = datasets.CIFAR10(
        root="data", train=False, download=False, transform=eval_tf,
    )
    val_aug = datasets.CIFAR10(
        root="data", train=False, download=False, transform=train_tf,
    )
    epochs = config["epochs"]
    if quick:
        train_set = Subset(train_set, range(5000))
        val_clean = Subset(val_clean, range(1000))
        val_aug = Subset(val_aug, range(1000))
        epochs = 1
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True,
    )
    clean_val_loader = DataLoader(
        val_clean, batch_size=config["batch_size"], shuffle=False,
    )
    augmented_val_loader = DataLoader(
        val_aug, batch_size=config["batch_size"], shuffle=False,
    )
    model = build_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    history = fit(
        model, train_loader, clean_val_loader, optimizer, classification_step,
        epochs=epochs, device=device,
    )
    print(f"{'epoch':>5} {'train_loss':>12} {'val_loss':>12} {'val_acc':>10}")
    for row in history:
        print(
            f"{row['epoch']:>5} {row['train_loss']:>12.4f} "
            f"{row['val_loss']:>12.4f} {row['val_acc']:>10.4f}"
        )
    for trial in range(1, 3):
        acc = accuracy(model, clean_val_loader, device)
        print(f"clean      trial {trial}  acc {acc:.4f}")
    augmented_values = []
    for trial in range(1, config["trials"] + 1):
        acc = accuracy(model, augmented_val_loader, device)
        augmented_values.append(acc)
        print(f"augmented  trial {trial}  acc {acc:.4f}")
    print(
        f"augmented  min {min(augmented_values):.4f}  "
        f"max {max(augmented_values):.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    train(quick=args.quick)


if __name__ == "__main__":
    main()
