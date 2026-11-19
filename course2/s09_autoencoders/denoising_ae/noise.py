from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import datasets
from torchvision.transforms import v2

from common.plotting import save_figure

NOISE_STRENGTH = 0.3
VAL_NOISE_SEED = 42


def add_noise(x, strength, generator=None):
    noise = torch.randn(x.shape, generator=generator)
    return (x + strength * noise).clamp(0, 1)


def make_val_noisy(x_val, strength, seed=VAL_NOISE_SEED):
    generator = torch.Generator().manual_seed(seed)
    return add_noise(x_val, strength, generator)


def main():
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    dataset = datasets.FashionMNIST(
        root="data", train=False, download=False, transform=transform
    )
    clean = torch.stack([dataset[index][0] for index in range(8)])
    noisy = make_val_noisy(clean, NOISE_STRENGTH)
    print(f"noise strength: {NOISE_STRENGTH}")
    print(f"noisy min/max: {noisy.min():.4f} {noisy.max():.4f}")
    print(f"values inside [0, 1]: {bool(((noisy >= 0) & (noisy <= 1)).all())}")
    torch.testing.assert_close(
        make_val_noisy(clean, NOISE_STRENGTH),
        make_val_noisy(clean, NOISE_STRENGTH),
    )
    print("same seed -> same noise: passed")

    fig, axes = plt.subplots(2, 8, figsize=(12, 3))
    for column in range(8):
        axes[0, column].imshow(
            clean[column, 0], cmap="gray", vmin=0, vmax=1
        )
        axes[1, column].imshow(
            noisy[column, 0], cmap="gray", vmin=0, vmax=1
        )
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    axes[0, 0].set_ylabel("Clean")
    axes[1, 0].set_ylabel("Noisy")
    fig.tight_layout()
    path = Path("outputs") / "denoising_ae" / "noisy_samples.png"
    print(f"saved: {save_figure(fig, path)}")


if __name__ == "__main__":
    main()
