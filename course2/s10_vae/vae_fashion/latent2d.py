import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.utils.data import DataLoader

from common.device import get_device
from common.plotting import save_figure
from common.seed import set_seed
from common.train_loop import fit
from s10_vae.vae_fashion.config import (
    BATCH_SIZE,
    BETA,
    MAX_GRAD_NORM,
    QUICK_EPOCHS,
    SEED,
)
from s10_vae.vae_fashion.interpolate import load_test_set
from s10_vae.vae_fashion.loss import make_vae_step_fn
from s10_vae.vae_fashion.model import VAE
from s10_vae.vae_fashion.samples import OUTPUT_DIR
from s10_vae.vae_fashion.train import (
    build_loaders,
    build_optimizer,
    build_scheduler,
)


LATENT_DIM_2D = 2
CHECKPOINT_2D_PATH = Path("checkpoints") / "vae_fashion" / "vae_latent2.pt"
RUN_DIR_2D = Path("runs") / "vae_fashion_latent2"
GRID_SIZE = 15
GRID_LIMIT = 3.0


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


def collect_means(model, loader, device):
    model.eval()
    mus = []
    labels = []
    with torch.inference_mode():
        for images, batch_labels in loader:
            mu, logvar = model.encode(images.to(device))
            mus.append(mu.cpu())
            labels.append(batch_labels.cpu())
    return torch.cat(mus), torch.cat(labels)


def plot_class_scatter(mu, labels, class_names, path):
    fig, ax = plt.subplots(figsize=(8, 6))
    for class_index, class_name in enumerate(class_names):
        points = mu[labels == class_index]
        ax.scatter(
            points[:, 0], points[:, 1], s=4, alpha=0.4, label=class_name
        )
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    ax.legend(markerscale=3, loc="upper left", bbox_to_anchor=(1.02, 1))
    fig.tight_layout()
    return save_figure(fig, path)


def decode_latent_grid(model, n, limit, device):
    model.eval()
    axis = torch.linspace(-limit, limit, n)
    z1, z2 = torch.meshgrid(axis, axis.flip(0), indexing="xy")
    z = torch.stack([z1, z2], dim=-1).reshape(-1, 2).to(device)
    with torch.inference_mode():
        images = torch.sigmoid(model.decode(z))
    return z, images


def save_grid_image(images, n, limit, path):
    height, width = images.shape[-2:]
    tiles = images.detach().cpu()[:, 0].reshape(n, n, height, width)
    canvas = tiles.permute(0, 2, 1, 3).reshape(n * height, n * width)
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(
        canvas, cmap="gray", vmin=0, vmax=1, origin="upper",
        extent=(-limit, limit, -limit, limit),
    )
    ax.set_xlabel("z1")
    ax.set_ylabel("z2")
    fig.tight_layout()
    return save_figure(fig, path)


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
    test_set = load_test_set()
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE)
    mu, labels = collect_means(model, test_loader, device)
    print(f"mu shape: {tuple(mu.shape)}")
    print(f"labels shape: {tuple(labels.shape)}")
    for axis in range(LATENT_DIM_2D):
        print(
            f"z{axis + 1} range: {mu[:, axis].min().item():.2f} .. "
            f"{mu[:, axis].max().item():.2f}"
        )
    scatter_path = plot_class_scatter(
        mu, labels, test_set.classes, OUTPUT_DIR / "latent2d_scatter.png"
    )
    print(f"saved scatter: {scatter_path}")
    z, images = decode_latent_grid(model, GRID_SIZE, GRID_LIMIT, device)
    print(f"top-left z: {z[0].tolist()}")
    print(f"bottom-right z: {z[-1].tolist()}")
    print(f"z shape: {tuple(z.shape)}")
    print(f"images shape: {tuple(images.shape)}")
    grid_path = save_grid_image(
        images, GRID_SIZE, GRID_LIMIT, OUTPUT_DIR / "latent2d_grid.png"
    )
    print(f"saved grid: {grid_path}")


if __name__ == "__main__":
    main()
