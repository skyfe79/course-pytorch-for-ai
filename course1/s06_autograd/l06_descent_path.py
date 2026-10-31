from pathlib import Path

import matplotlib.pyplot as plt
import torch


def draw_contour():
    xs = torch.linspace(-5, 5, 200)
    ys = torch.linspace(-4, 4, 200)
    X, Y = torch.meshgrid(xs, ys, indexing="xy")
    Z = X ** 2 + 3 * Y ** 2
    print(f"{X.shape=}")
    print(f"{Z.shape=}")

    fig, ax = plt.subplots()
    ax.contour(X, Y, Z, levels=20)
    ax.set_aspect("equal")
    return fig, ax


def main():
    fig, ax = draw_contour()

    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/l06_descent_path.png")
    plt.show()


if __name__ == "__main__":
    main()
