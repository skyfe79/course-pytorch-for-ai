from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from common.seed import set_seed


DATA_SIZE = 256
DATA_SEED = 42
X_MIN = -torch.pi
X_MAX = torch.pi


def target_curve(x):
    return (
        torch.sin(2 * x)
        + 0.4 * torch.sin(5 * x)
        + 0.2 * torch.sin(9 * x)
        + 0.1 * torch.sin(13 * x)
    )


def make_data(n, seed):
    set_seed(seed)
    x = torch.linspace(X_MIN, X_MAX, n, dtype=torch.float32).reshape(-1, 1)
    y = target_curve(x) + 0.03 * torch.randn_like(x)
    return x, y


def fit_line(x, y, steps, lr):
    model = nn.Linear(1, 1).to(device=x.device, dtype=x.dtype)
    loss_fn = nn.MSELoss()
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
    with torch.no_grad():
        final_loss = loss_fn(model(x), y).item()
    return model, final_loss


def main():
    x, y = make_data(DATA_SIZE, DATA_SEED)
    print(f"x.shape: {x.shape}")
    print(f"y.shape: {y.shape}")
    model, final_loss = fit_line(x, y, steps=500, lr=0.05)
    print(f"line final MSE: {final_loss:.6f}")
    print(f"y variance (mean baseline MSE): {y.var(unbiased=False).item():.6f}")

    curve_x = torch.linspace(X_MIN, X_MAX, 1000).reshape(-1, 1)
    with torch.no_grad():
        line_y = model(curve_x)
    plt.subplots(figsize=(10, 4), layout="constrained")
    plt.scatter(x.numpy(), y.numpy(), s=10, alpha=0.4, label="Training data")
    plt.plot(curve_x.numpy(), target_curve(curve_x).numpy(), label="Target curve")
    plt.plot(curve_x.numpy(), line_y.numpy(), label="Fitted line")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("A wiggly target and a straight-line baseline")
    plt.legend()
    Path("outputs").mkdir(exist_ok=True)
    path = Path("outputs/target_vs_line.png")
    plt.savefig(path, dpi=150)
    print(f"saved: {path}")
    plt.show()


if __name__ == "__main__":
    main()
