import argparse
import dataclasses
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from common.device import get_device
from common.run_log import save_config
from common.seed import set_seed
from common.train_loop import fit
from s07_cifar10.cifar_classifier.config import Config
from s07_cifar10.cifar_classifier.data import make_loaders
from s07_cifar10.cifar_classifier.model import CifarCNN


def classification_step_fn(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    device: torch.device | str,
) -> tuple[torch.Tensor, dict[str, float]]:
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    acc = (logits.argmax(dim=1) == labels).float().mean().item()
    return loss, {"acc": acc}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=Config().subset)
    parser.add_argument("--epochs", type=int, default=Config().epochs)
    args = parser.parse_args()
    if args.subset is not None and args.subset < 0:
        parser.error("--subset must be non-negative; use 0 for the full split")
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    cfg = Config(subset=args.subset or None, epochs=args.epochs)
    set_seed(cfg.seed)
    device = get_device()
    train_loader, val_loader, _, _ = make_loaders(cfg)
    model = CifarCNN().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=cfg.lr)
    run_dir = Path("runs") / "cifar_classifier" / cfg.run_name
    log_path = run_dir / "log.csv"
    log_path.unlink(missing_ok=True)
    save_config(run_dir, dataclasses.asdict(cfg))
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        step_fn=classification_step_fn,
        epochs=cfg.epochs,
        device=device,
        run_dir=run_dir,
    )
    for row in history:
        print(
            f"epoch {row['epoch']}  train_loss {row['train_loss']:.4f}  "
            f"val_loss {row['val_loss']:.4f}  val_acc {row['val_acc']:.4f}"
        )
    print(f"Log: {log_path}")
    print(f"Config: {run_dir / 'config.json'}")


if __name__ == "__main__":
    main()
