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


def descend2d(lr, steps=30):
    p = torch.tensor([-4.0, 3.0], requires_grad=True)
    pts = [p.detach().clone()]

    for _ in range(steps):
        f = p[0] ** 2 + 3 * p[1] ** 2
        f.backward()
        with torch.no_grad():
            p -= lr * p.grad
        p.grad.zero_()
        pts.append(p.detach().clone())

    return torch.stack(pts)


def main():
    fig, ax = draw_contour()
    for lr in (0.1, 0.3):
        path = descend2d(lr)
        ax.plot(path[:, 0], path[:, 1], marker="o", label=f"lr={lr}")
        print(f"{lr=}, {path.shape=}")
        print(f"{path[1]=}, {path[-1]=}")
    ax.legend()

    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/l06_descent_path.png")
    plt.show()


if __name__ == "__main__":
    main()
