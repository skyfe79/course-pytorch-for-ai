from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.linalg_tools import pca_fit, pca_project
from common.seed import set_seed


def main():
    set_seed(0)

    center_scale = 5.0
    noise_scale = 1.0
    n_per_cluster = 100
    centers = torch.randn(3, 10, dtype=torch.float64) * center_scale
    clusters = [
        centers[c]
        + torch.randn(n_per_cluster, 10, dtype=torch.float64) * noise_scale
        for c in range(3)
    ]
    X = torch.cat(clusters)
    labels = torch.arange(3).repeat_interleave(n_per_cluster)
    print(f"{X.shape=}")
    print(f"{labels.shape=}")
    print(f"{torch.bincount(labels)=}")

    mean, components, explained = pca_fit(X, 2)
    Z = pca_project(X, mean, components)
    explained_ratio = (explained / explained.sum())[:2]
    print(f"{Z.shape=}")
    print(f"{explained_ratio=}")
    print(f"{explained_ratio.sum()=}")

    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4))
    left.scatter(Z[:, 0], Z[:, 1])
    left.set_title("Without labels")
    right.scatter(Z[:, 0], Z[:, 1], c=labels)
    right.set_title("Colored by cluster")
    for ax in (left, right):
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
    fig.tight_layout()

    out = Path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "pca_scatter.png"
    fig.savefig(path)
    print(f"saved {path}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
