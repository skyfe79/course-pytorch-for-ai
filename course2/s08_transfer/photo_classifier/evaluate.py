import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from common.device import get_device
from s08_transfer.photo_classifier.data import build_datasets, make_loaders
from s08_transfer.photo_classifier.model import build_model


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    num_classes: int,
    device: torch.device | str,
) -> tuple[float, list[tuple[int, int]]]:
    correct = [0] * num_classes
    total = [0] * num_classes
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            predictions = model(images).argmax(dim=1)
            matches = predictions == labels
            for label in range(num_classes):
                mask = labels == label
                correct[label] += (matches & mask).sum().item()
                total[label] += mask.sum().item()

    accuracy = sum(correct) / max(sum(total), 1)
    return accuracy, list(zip(correct, total))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("assets/photo_classes"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints/photo_classifier/baseline.pt"),
    )
    args = parser.parse_args()
    if not args.root.is_dir():
        print(f"Put photos in {args.root}/<class>/<session>_<n>.jpg")
        return
    if not args.checkpoint.is_file():
        print(
            "Train first: uv run python -m s08_transfer.photo_classifier.train"
        )
        return

    device = get_device()
    classes, train, val, test = build_datasets(args.root, args.seed)
    _, _, loader = make_loaders(train, val, test, args.batch_size)
    model = build_model(len(classes)).to(device)
    model.load_state_dict(
        torch.load(args.checkpoint, map_location=device, weights_only=True)
    )
    accuracy, per_class = evaluate(model, loader, len(classes), device)
    correct = sum(c for c, _ in per_class)
    total = sum(t for _, t in per_class)
    print(f"test accuracy: {accuracy:.4f} ({correct}/{total})")
    for name, (c, t) in zip(classes, per_class):
        acc = c / max(t, 1)
        print(f"{name}: {acc:.4f} ({c}/{t})")


if __name__ == "__main__":
    main()
