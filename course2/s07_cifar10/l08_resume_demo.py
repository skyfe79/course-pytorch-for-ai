import argparse
from pathlib import Path

import torch

from common.device import get_device
from common.seed import set_seed
from common.train_loop import classification_step, fit
from s07_cifar10.l02_augmented_validation import build_cnn
from s07_cifar10.l07_quick_run import build_loaders
from s07_cifar10.l07_quick_run import config as quick_config

config = {
    **quick_config,
    "epochs": 4,
    "stop_after": 2,
}


def run(
    quick: bool = False,
    fresh: bool = False,
    stop_after: int = 2,
) -> None:
    total_epochs = config["epochs"]
    if not 0 < stop_after < total_epochs:
        raise ValueError("stop_after must be between 1 and total_epochs - 1")
    run_dir = Path("runs/s07_resume_demo")
    checkpoint_path = run_dir / "checkpoint.pt"
    log_path = run_dir / "log.csv"
    if fresh:
        checkpoint_path.unlink(missing_ok=True)
        log_path.unlink(missing_ok=True)
    resuming = checkpoint_path.exists()
    if not resuming:
        log_path.unlink(missing_ok=True)
    set_seed(config["seed"])
    device = get_device()
    train_loader, val_loader = build_loaders(
        subset_size=5000 if quick else None,
        val_subset_size=1000 if quick else None,
    )
    model = build_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=total_epochs * len(train_loader),
    )
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        step_fn=classification_step,
        scheduler=scheduler,
        epochs=total_epochs if resuming else stop_after,
        device=device,
        run_dir=run_dir,
        checkpoint_path=checkpoint_path,
    )
    for row in history:
        print(
            f"epoch {row['epoch']}  train_loss {row['train_loss']:.4f}  "
            f"val_acc {row['val_acc']:.4f}  lr {row['lr']:.6g}"
        )
    if not resuming:
        print(
            f"Stopped after {stop_after}/{total_epochs} epochs. "
            "Run the same command again to resume; omit --fresh if used."
        )
    else:
        print(f"Training complete: {total_epochs} epochs.")
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Log: {log_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--stop-after", type=int, default=config["stop_after"])
    args = parser.parse_args()
    if not 0 < args.stop_after < config["epochs"]:
        parser.error(
            f"--stop-after must be between 1 and {config['epochs'] - 1}"
        )
    run(quick=args.quick, fresh=args.fresh, stop_after=args.stop_after)


if __name__ == "__main__":
    main()
