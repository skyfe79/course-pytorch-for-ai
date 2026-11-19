import argparse

import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed
from common.train_loop import classification_step, fit
from s07_cifar10.l02_augmented_validation import build_cnn
from s07_cifar10.l03_channel_stats import compute_channel_stats

config = {
    "seed": 0,
    "lr": 1e-3,
    "batch_size": 128,
    "epochs": 5,
}


def build_transforms(
    quick: bool = False,
) -> tuple[v2.Compose, v2.Compose, torch.Tensor, torch.Tensor]:
    mean, std = compute_channel_stats(quick=quick)
    train_tf = v2.Compose([
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean.tolist(), std.tolist()),
    ])
    eval_tf = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean.tolist(), std.tolist()),
    ])
    return train_tf, eval_tf, mean, std


def train_model(
    quick: bool = False,
) -> tuple[
    nn.Module, torch.device, DataLoader, list[str], torch.Tensor, torch.Tensor,
]:
    set_seed(config["seed"])
    device = get_device()
    train_tf, eval_tf, mean, std = build_transforms(quick=quick)
    train_set = datasets.CIFAR10(
        root="data", train=True, download=False, transform=train_tf,
    )
    val_set = datasets.CIFAR10(
        root="data", train=False, download=False, transform=eval_tf,
    )
    class_names = val_set.classes
    epochs = config["epochs"]
    if quick:
        train_set = Subset(train_set, range(5000))
        val_set = Subset(val_set, range(1000))
        epochs = 1
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=config["batch_size"], shuffle=False,
    )
    print(
        f"Train images: {len(train_set)}, "
        f"validation images: {len(val_set)}, epochs: {epochs}"
    )
    model = build_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        step_fn=classification_step,
        epochs=epochs,
        device=device,
    )
    for row in history:
        print(
            f"epoch {row['epoch']}  train_loss {row['train_loss']:.4f}  "
            f"val_loss {row['val_loss']:.4f}  val_acc {row['val_acc']:.4f}"
        )
    return model, device, val_loader, class_names, mean, std


def per_class_accuracy(
    model, loader, device, num_classes: int = 10,
) -> tuple[torch.Tensor, torch.Tensor]:
    correct = torch.zeros(num_classes, dtype=torch.int64)
    total = torch.zeros(num_classes, dtype=torch.int64)
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            for class_index in range(num_classes):
                mask = labels == class_index
                total[class_index] += mask.sum()
                correct[class_index] += (
                    predictions[mask] == class_index
                ).sum()
    return correct, total


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    model, device, val_loader, class_names, _, _ = train_model(
        quick=args.quick,
    )
    correct, total = per_class_accuracy(
        model, val_loader, device, num_classes=len(class_names),
    )
    accuracies = correct.to(torch.float64) / total
    print(f"{'class':<12} {'correct':>7} {'total':>7} {'accuracy':>10}")
    for name, count, size, accuracy in zip(
        class_names, correct, total, accuracies,
    ):
        print(
            f"{name:<12} {count.item():>7} {size.item():>7} "
            f"{accuracy.item():>10.4f}"
        )
    overall = correct.sum().to(torch.float64) / total.sum()
    print(f"Overall accuracy: {overall.item():.4f}")
    print(f"Mean per-class accuracy: {accuracies.mean().item():.4f}")


if __name__ == "__main__":
    main()
