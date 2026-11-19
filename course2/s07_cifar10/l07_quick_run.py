import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets

from common.device import get_device
from common.seed import set_seed
from common.train_loop import classification_step, fit
from s07_cifar10.l02_augmented_validation import build_cnn
from s07_cifar10.l05_per_class_accuracy import build_transforms
from s07_cifar10.l05_per_class_accuracy import config as base_config

config = {
    **base_config,
    "epochs": 3,
    "subset_size": 5000,
}


def fixed_subset(
    dataset: Dataset, subset_size: int | None, seed: int,
) -> Dataset:
    if subset_size is None:
        return dataset
    if subset_size <= 0:
        raise ValueError("subset_size must be positive or None")
    indices = torch.randperm(
        len(dataset), generator=torch.Generator().manual_seed(seed),
    )[:subset_size]
    return Subset(dataset, indices)


def build_loaders(
    subset_size: int | None = None,
    val_subset_size: int | None = None,
) -> tuple[DataLoader, DataLoader]:
    train_tf, eval_tf, _, _ = build_transforms()
    train_set = datasets.CIFAR10(
        root="data", train=True, download=False, transform=train_tf,
    )
    val_set = datasets.CIFAR10(
        root="data", train=False, download=False, transform=eval_tf,
    )
    train_set = fixed_subset(train_set, subset_size, config["seed"])
    val_set = fixed_subset(val_set, val_subset_size, config["seed"])
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True,
    )
    val_loader = DataLoader(
        val_set, batch_size=config["batch_size"], shuffle=False,
    )
    return train_loader, val_loader


def run(
    subset_size: int | None = 5000,
    epochs: int = 3,
    log_dir: str | Path = "runs/s07_quick_run",
) -> None:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if subset_size is not None and subset_size <= 0:
        raise ValueError("subset_size must be positive or None")
    set_seed(config["seed"])
    device = get_device()
    train_loader, val_loader = build_loaders(subset_size=subset_size)
    subset_name = "full" if subset_size is None else f"subset{subset_size}"
    run_dir = Path(log_dir) / f"{subset_name}_epochs{epochs}"
    log_path = run_dir / "log.csv"
    log_path.unlink(missing_ok=True)
    model = build_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs * len(train_loader),
    )
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        step_fn=classification_step,
        scheduler=scheduler,
        epochs=epochs,
        device=device,
        run_dir=run_dir,
    )
    for row in history:
        print(
            f"epoch {row['epoch']}  train_loss {row['train_loss']:.4f}  "
            f"val_acc {row['val_acc']:.4f}  seconds {row['seconds']:.2f}"
        )
    print(f"Log: {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=config["subset_size"])
    parser.add_argument("--epochs", type=int, default=config["epochs"])
    args = parser.parse_args()
    if args.subset < 0:
        parser.error("--subset must be non-negative; use 0 for the full set")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    run(subset_size=args.subset or None, epochs=args.epochs)


if __name__ == "__main__":
    main()
