from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.testing import assert_close

from s03_optimizers.l01_optimizer_interface import SGD
from s03_optimizers.l03_momentum_sgd import MomentumSGD


START = [-8.0, 1.0]
LR = 0.075
MOMENTUM = 0.5
STEPS = 30
OUTPUT_PATH = Path("outputs/s03_optimizers/momentum_path.png")


def f(p):
    return 0.5 * (p[0] ** 2 + 25 * p[1] ** 2)


def run(opt_cls, steps, start, **kw):
    p = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    opt = opt_cls([p], **kw)
    path = [p.detach().clone()]
    for _ in range(steps):
        opt.zero_grad()
        f(p).backward()
        opt.step()
        path.append(p.detach().clone())
    return torch.stack(path)


if __name__ == "__main__":
    sgd_path = run(SGD, STEPS, START, lr=LR)
    momentum_path = run(MomentumSGD, STEPS, START, lr=LR, momentum=MOMENTUM)
    ref_path = run(torch.optim.SGD, STEPS, START, lr=LR, momentum=MOMENTUM)

    for label, path in (("SGD", sgd_path), ("momentum", momentum_path)):
        distance = torch.linalg.vector_norm(path[-1]).item()
        sign_changes = (path[:-1, 1] * path[1:, 1] < 0).sum().item()
        print(
            f"{label}: final={path[-1].tolist()}, "
            f"distance={distance:.6f}, y_sign_changes={sign_changes}"
        )
    assert_close(momentum_path, ref_path, rtol=0, atol=0)
    print("PASS: MomentumSGD path matches torch.optim.SGD (rtol=0, atol=0)")

    paths = torch.cat((sgd_path, momentum_path)).numpy()
    x = np.linspace(paths[:, 0].min() - 0.5, paths[:, 0].max() + 0.5, 400)
    y = np.linspace(paths[:, 1].min() - 0.4, paths[:, 1].max() + 0.4, 250)
    xx, yy = np.meshgrid(x, y)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.contour(xx, yy, f((xx, yy)), levels=[0.1, 0.5, 1, 2, 4, 8, 16, 32, 48])
    for label, path in (("SGD", sgd_path), ("momentum", momentum_path)):
        points = path.numpy()
        ax.plot(points[:, 0], points[:, 1], "o-", markersize=4, label=label)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Momentum on an elongated quadratic")
    ax.set_aspect("equal", adjustable="box")
    ax.legend()
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved: {OUTPUT_PATH}")
