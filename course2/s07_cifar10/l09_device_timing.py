import argparse
import statistics
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets

from common.device import get_device
from common.seed import set_seed
from s07_cifar10.l02_augmented_validation import build_cnn
from s07_cifar10.l05_per_class_accuracy import build_transforms, config
from s07_cifar10.l07_quick_run import fixed_subset


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def train_epoch(model, loader, optimizer, device) -> None:
    model.train()
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def time_epoch(
    device: torch.device, loader: DataLoader, repeats: int,
) -> float:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    set_seed(config["seed"])
    model = build_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    train_epoch(model, loader, optimizer, device)
    times = []
    for _ in range(repeats):
        sync(device)
        started_at = time.perf_counter()
        train_epoch(model, loader, optimizer, device)
        sync(device)
        times.append(time.perf_counter() - started_at)
    return statistics.median(times)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if args.repeats <= 0:
        parser.error("--repeats must be positive")
    repeats = 1 if args.quick else args.repeats
    devices = [torch.device("cpu")]
    accelerator = get_device()
    if accelerator.type != "cpu":
        devices.append(accelerator)
    set_seed(config["seed"])
    _, eval_tf, _, _ = build_transforms(quick=args.quick)
    train_set = datasets.CIFAR10(
        root="data", train=True, download=False, transform=eval_tf,
    )
    train_set = fixed_subset(
        train_set, 5000 if args.quick else None, config["seed"],
    )
    loader = DataLoader(train_set, batch_size=128, shuffle=False)
    results = [
        (device, time_epoch(device, loader, repeats)) for device in devices
    ]
    print(f"{'device':<10} {'seconds per epoch (median)':>26}")
    for device, seconds in results:
        print(f"{str(device):<10} {seconds:>26.2f}")
    if len(results) > 1:
        ratio = results[0][1] / results[1][1]
        print(f"CPU/{accelerator} time ratio: {ratio:.2f}x")
    else:
        print("No accelerator was found; only CPU was timed.")


if __name__ == "__main__":
    main()
