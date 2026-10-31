import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch


def main():
    xs = torch.linspace(-1, 1, 11)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    print(f"{X.shape=}")
    print(f"{points.shape=}")
    print(f"{points[:3]=}")

    th = math.radians(30)
    rot = torch.tensor([
        [math.cos(th), -math.sin(th)],
        [math.sin(th), math.cos(th)],
    ])
    scale = torch.tensor([[2., 0.], [0., 0.5]])
    shear = torch.tensor([[1., 0.5], [0., 1.]])
    rotated = points @ rot.T
    print(f"{torch.allclose(points.norm(dim=1), rotated.norm(dim=1))=}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, M, name in zip(
        axes, [rot, scale, shear], ["rotate", "scale", "shear"]
    ):
        moved = points @ M.T
        print(f"{moved.shape=}")
        ax.scatter(points[:, 0], points[:, 1], s=6, color="gray")
        ax.scatter(moved[:, 0], moved[:, 1], s=6)
        ax.set_title(name)
        ax.set_aspect("equal")

    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/l04_grid_transforms.png")
    plt.show()


if __name__ == "__main__":
    main()
