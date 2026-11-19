from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch.nn import functional as F

from common.plotting import save_figure
from s06_cnn.filter_lab.kernels import KERNELS
from s06_cnn.filter_lab.photo import load_photo


def apply_all(photo: torch.Tensor) -> dict[str, torch.Tensor]:
    return {
        name: F.conv2d(photo, kernel[None, None], padding=1)
        for name, kernel in KERNELS.items()
    }


def plot_grid(
    photo: torch.Tensor,
    results: dict[str, torch.Tensor],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(1, 5, figsize=(20, 4))
    axes[0].imshow(photo[0, 0], cmap="gray", vmin=0, vmax=1)
    axes[0].set_title("original")
    axes[0].axis("off")

    for ax, (name, result) in zip(axes[1:], results.items()):
        if KERNELS[name].sum().item() == 0:
            m = result.abs().max().item()
            ax.imshow(result[0, 0], cmap="RdBu_r", vmin=-m, vmax=m)
        else:
            ax.imshow(result[0, 0], cmap="gray", vmin=0, vmax=1)
        ax.set_title(name)
        ax.axis("off")

    fig.tight_layout()
    return save_figure(fig, out_path)


def main() -> None:
    try:
        photo = load_photo()
    except FileNotFoundError as error:
        print(error)
        return

    results = apply_all(photo)
    print(f"Photo shape: {tuple(photo.shape)}")
    print(f"{'Kernel':<12} {'Shape':<20} {'Min':>9} {'Max':>9}")
    for name, result in results.items():
        assert result.shape == photo.shape
        print(
            f"{name:<12} {str(tuple(result.shape)):<20} "
            f"{result.min().item():>9.4f} {result.max().item():>9.4f}"
        )

    out_path = plot_grid(photo, results, Path("outputs/filter_lab/kernel_grid.png"))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
