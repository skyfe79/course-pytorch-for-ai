import argparse
from pathlib import Path

import torch

from common.device import get_device
from common.seed import set_seed
from common.train_loop import fit
from s10_vae.vae_fashion.config import (
    BETA,
    MAX_GRAD_NORM,
    QUICK_EPOCHS,
    SEED,
)
from s10_vae.vae_fashion.loss import make_vae_step_fn
from s10_vae.vae_fashion.model import VAE
from s10_vae.vae_fashion.train import (
    build_loaders,
    build_optimizer,
    build_scheduler,
)


LATENT_DIM_2D = 2
CHECKPOINT_2D_PATH = Path("checkpoints") / "vae_fashion" / "vae_latent2.pt"
RUN_DIR_2D = Path("runs") / "vae_fashion_latent2"


def train_latent2d(quick, device):
    model = VAE(latent_dim=LATENT_DIM_2D).to(device)
    train_loader, val_loader = build_loaders(quick=quick)
    optimizer = build_optimizer(model)
    epochs = 1 if quick else QUICK_EPOCHS
    total_steps = epochs * len(train_loader)
    scheduler = build_scheduler(optimizer, total_steps)
    (RUN_DIR_2D / "log.csv").unlink(missing_ok=True)
    history = fit(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        step_fn=make_vae_step_fn(BETA),
        scheduler=scheduler,
        epochs=epochs,
        device=device,
        run_dir=RUN_DIR_2D,
        max_grad_norm=MAX_GRAD_NORM,
        monitor="val_loss",
        patience=epochs,
    )
    CHECKPOINT_2D_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_2D_PATH)
    return model, history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    set_seed(SEED)
    device = get_device()
    model, history = train_latent2d(args.quick, device)
    print("epoch  train_loss  val_loss  val_recon  val_kl  grad_norm")
    for row in history:
        print(
            f"{row['epoch']:>5}  {row['train_loss']:>10.4f}  "
            f"{row['val_loss']:>8.4f}  {row['val_recon']:>9.4f}  "
            f"{row['val_kl']:>6.4f}  {row['train_grad_norm']:>9.4f}"
        )
    best_row = min(history, key=lambda row: row["val_loss"])
    print(
        f"selected epoch: {best_row['epoch']} "
        f"val_loss: {best_row['val_loss']:.4f} "
        f"val_recon: {best_row['val_recon']:.4f} "
        f"val_kl: {best_row['val_kl']:.4f}"
    )
    print(f"saved checkpoint: {CHECKPOINT_2D_PATH}")


if __name__ == "__main__":
    main()
