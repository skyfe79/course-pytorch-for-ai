import matplotlib.pyplot as plt
import torch

from common.seed import set_seed
from s07_first_models.boundary_explorer.datasets import make_blobs


def paint_boundary(predict, X, y, ax, steps=200):
    x_min = X[:, 0].min().item() - 0.5
    x_max = X[:, 0].max().item() + 0.5
    y_min = X[:, 1].min().item() - 0.5
    y_max = X[:, 1].max().item() + 0.5
    xs = torch.linspace(x_min, x_max, steps)
    ys = torch.linspace(y_min, y_max, steps)
    gx, gy = torch.meshgrid(xs, ys, indexing="xy")
    grid = torch.stack([gx.ravel(), gy.ravel()], dim=1)

    with torch.no_grad():
        scores = predict(grid)
    cls = scores.argmax(dim=1).reshape(gx.shape)
    num_classes = scores.shape[1]
    levels = torch.arange(num_classes + 1) - 0.5
    cmap = plt.get_cmap("tab10", num_classes)
    ax.contourf(
        gx, gy, cls, levels=levels, cmap=cmap, alpha=0.3,
        vmin=-0.5, vmax=num_classes - 0.5,
    )
    ax.scatter(
        X[:, 0], X[:, 1], c=y, cmap=cmap, s=25,
        vmin=-0.5, vmax=num_classes - 0.5,
        edgecolors="black", linewidths=0.5,
    )
    ax.set_aspect("equal")
    return cls


def main():
    X, y = make_blobs(300, 0)
    set_seed(1)
    W = torch.randn(2, 3)
    b = torch.randn(3)

    def predict(points):
        return points @ W + b

    fig, ax = plt.subplots(figsize=(6, 5))
    cls = paint_boundary(predict, X, y, ax)
    ax.set_title("random linear model on blobs")
    print(f"grid classes shape: {tuple(cls.shape)}")
    print(f"grid class counts: {torch.bincount(cls.ravel(), minlength=3)}")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
