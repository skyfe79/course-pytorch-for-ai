from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.plotting import save_figure
from s06_cnn.filter_lab.cnn import load_model


def plot_filters(w: torch.Tensor, out_path: Path) -> Path:
    fig, axes = plt.subplots(2, 4, figsize=(8, 4), layout="constrained")
    m = w.abs().max().item()
    for i, (ax, kernel) in enumerate(zip(axes.flat, w[:, 0])):
        im = ax.imshow(kernel, cmap="RdBu_r", vmin=-m, vmax=m)
        ax.set_title(f"filter {i}")
        ax.axis("off")

    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8)
    return save_figure(fig, out_path)


def main() -> None:
    try:
        model = load_model()
    except FileNotFoundError as error:
        print(error)
        return

    w = model.conv1.weight.detach().cpu()
    print(f"Weight shape: {tuple(w.shape)}")
    for i, kernel in enumerate(w[:, 0]):
        print(f"filter {i}  sum {kernel.sum().item(): .4f}")
        for row in kernel:
            print(" ".join(f"{value.item(): .2f}" for value in row))

    out_path = plot_filters(w, Path("outputs/filter_lab/learned_filters.png"))
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
