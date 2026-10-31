import matplotlib.pyplot as plt
import torch

from common.seed import set_seed


def make_blobs(n, seed):
    set_seed(seed)
    centers = torch.tensor(
        [[-2.0, -1.5], [2.0, -1.5], [0.0, 2.0]], dtype=torch.float32
    )
    y = torch.arange(n, dtype=torch.long) % 3
    X = centers[y] + 0.7 * torch.randn(n, 2, dtype=torch.float32)
    return X, y


def make_moons(n, seed):
    set_seed(seed)
    y = torch.arange(n, dtype=torch.long) % 2
    angles = torch.rand(n, dtype=torch.float32) * torch.pi
    x = torch.where(y == 0, angles.cos(), 1.0 - angles.cos())
    z = torch.where(y == 0, angles.sin(), 0.5 - angles.sin())
    X = torch.stack([x, z], dim=1).to(torch.float32)
    X = X + 0.12 * torch.randn(n, 2, dtype=torch.float32)
    return X, y


def make_rings(n, seed):
    set_seed(seed)
    y = torch.arange(n, dtype=torch.long) % 2
    angles = torch.rand(n, dtype=torch.float32) * 2.0 * torch.pi
    radii = 1.0 + y.to(torch.float32)
    radii = radii + 0.08 * torch.randn(n, dtype=torch.float32)
    X = torch.stack(
        [radii * angles.cos(), radii * angles.sin()], dim=1
    ).to(torch.float32)
    return X, y


def main():
    n = 300
    seed = 0
    datasets = [
        ("blobs", make_blobs(n, seed)),
        ("moons", make_moons(n, seed)),
        ("rings", make_rings(n, seed)),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, (X, y)) in zip(axes, datasets):
        print(
            f"{name}  X {tuple(X.shape)} {X.dtype}  "
            f"y {tuple(y.shape)} {y.dtype}"
        )
        print(f"{name} class counts: {torch.bincount(y)}")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap="tab10", s=20)
        ax.set_title(name)
        ax.set_aspect("equal")

    X1, y1 = make_moons(n, seed)
    X2, y2 = make_moons(n, seed)
    print(f"moons reproducible: {torch.equal(X1, X2) and torch.equal(y1, y2)}")
    fig.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
