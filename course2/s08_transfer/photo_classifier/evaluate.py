import argparse
import json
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
        "--checkpoints",
        nargs="+",
        default=["baseline", "unfreeze_layer4"],
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/photo_classifier/compare.json"),
    )
    args = parser.parse_args()
    if not args.root.is_dir():
        print(f"Put photos in {args.root}/<class>/<session>_<n>.jpg")
        return
    checkpoint_dir = Path("checkpoints") / "photo_classifier"
    missing = [
        name for name in args.checkpoints
        if not (checkpoint_dir / f"{name}.pt").is_file()
    ]
    for name in missing:
        command = "uv run python -m s08_transfer.photo_classifier.train"
        if name.startswith("unfreeze_"):
            command += f" --unfreeze {name.removeprefix('unfreeze_')}"
        print(f"Train first: {command}")
    if missing:
        return

    device = get_device()
    classes, train, val, test = build_datasets(args.root, args.seed)
    _, val_loader, test_loader = make_loaders(
        train, val, test, args.batch_size,
    )
    name_width = max(16, max(len(name) for name in args.checkpoints))
    print(
        f"{'checkpoint':<{name_width}} {'val acc':>8} "
        f"{'test acc (correct/total)':>24}  per-class test acc"
    )
    results = {}
    for name in args.checkpoints:
        model = build_model(len(classes)).to(device)
        model.load_state_dict(torch.load(
            checkpoint_dir / f"{name}.pt",
            map_location=device,
            weights_only=True,
        ))
        val_accuracy, _ = evaluate(model, val_loader, len(classes), device)
        test_accuracy, counts = evaluate(
            model, test_loader, len(classes), device,
        )
        correct = sum(c for c, _ in counts)
        total = sum(t for _, t in counts)
        per_class = {
            class_name: {
                "correct": c,
                "total": t,
                "accuracy": c / max(t, 1),
            }
            for class_name, (c, t) in zip(classes, counts)
        }
        results[name] = {
            "val_accuracy": val_accuracy,
            "test_accuracy": test_accuracy,
            "test_correct": correct,
            "test_total": total,
            "per_class": per_class,
        }
        test_summary = f"{test_accuracy:.4f} ({correct}/{total})"
        class_summary = ", ".join(
            f"{class_name}: {values['accuracy']:.4f} "
            f"({values['correct']}/{values['total']})"
            for class_name, values in per_class.items()
        )
        print(
            f"{name:<{name_width}} {val_accuracy:>8.4f} "
            f"{test_summary:>24}  {class_summary}"
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {"seed": args.seed, "checkpoints": results},
            ensure_ascii=False,
            indent=2,
        ) + "\n",
        encoding="utf-8",
    )
    print(f"saved comparison: {args.output}")


if __name__ == "__main__":
    main()
