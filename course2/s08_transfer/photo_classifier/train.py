import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from common.device import get_device
from common.seed import set_seed
from common.train_loop import fit
from s08_transfer.photo_classifier.data import build_datasets, make_loaders
from s08_transfer.photo_classifier.model import (
    build_model,
    freeze_bn,
    trainable_parameters,
)


def classification_step_fn(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    device: torch.device | str,
) -> tuple[torch.Tensor, dict[str, float]]:
    freeze_bn(model)
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    acc = (logits.argmax(dim=1) == labels).float().mean().item()
    return loss, {"acc": acc}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("assets/photo_classes"),
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--patience", type=int, default=None)
    args = parser.parse_args()
    if not args.root.is_dir():
        print(f"Put photos in {args.root}/<class>/<session>_<n>.jpg")
        return
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.patience is not None and args.patience <= 0:
        parser.error("--patience must be positive")

    set_seed(args.seed)
    device = get_device()
    classes, train, val, test = build_datasets(args.root, args.seed)
    train_loader, val_loader, _ = make_loaders(
        train, val, test, args.batch_size,
    )
    model = build_model(len(classes)).to(device)
    optimizer = torch.optim.AdamW(trainable_parameters(model), lr=args.lr)
    run_dir = Path("runs") / "photo_classifier" / "baseline"
    log_path = run_dir / "log.csv"
    log_path.unlink(missing_ok=True)
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        step_fn=classification_step_fn,
        epochs=args.epochs,
        device=device,
        run_dir=run_dir,
        monitor="val_loss",
        patience=args.patience if args.patience is not None else args.epochs,
    )
    best_row = min(history, key=lambda row: row["val_loss"])
    print(
        f"selected epoch: {best_row['epoch']} "
        f"val_loss: {best_row['val_loss']:.4f} "
        f"val_acc: {best_row['val_acc']:.4f}"
    )
    path = Path("checkpoints") / "photo_classifier" / "baseline.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)
    print(f"saved checkpoint: {path}")


if __name__ == "__main__":
    main()
