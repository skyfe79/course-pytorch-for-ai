from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch import nn

from common.seed import set_seed


def fold_two_linears(x):
    two = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    W1, b1 = two[0].weight, two[0].bias
    W2, b2 = two[1].weight, two[1].bias
    one = nn.Linear(3, 2)
    with torch.no_grad():
        one.weight.copy_(W2 @ W1)
        one.bias.copy_(W2 @ b1 + b2)
    print(f"{one.weight.shape=}")
    print(f"{sum(p.numel() for p in two.parameters())=}")
    print(f"{sum(p.numel() for p in one.parameters())=}")
    print(f"{torch.allclose(two(x), one(x), atol=1e-6)=}")
    return two, one


def compare_with_relu(two, one, x):
    with_relu = nn.Sequential(two[0], nn.ReLU(), two[1])
    print(with_relu)
    with torch.no_grad():
        print(f"{torch.allclose(with_relu(x), one(x), atol=1e-6)=}")
        max_diff = (with_relu(x) - one(x)).abs().max().item()
    print(f"{max_diff=:.6f}")


def plot_activations():
    x = torch.linspace(-5, 5, 200)
    sample_x = torch.tensor([-2.0, 0.0, 2.0])
    activations = [
        ("ReLU", F.relu),
        ("Tanh", torch.tanh),
        ("Sigmoid", torch.sigmoid),
        ("GELU", F.gelu),
    ]
    fig, ax = plt.subplots(figsize=(8, 5))
    for name, f in activations:
        ax.plot(x, f(x), label=name)
        values = ", ".join(f"{value:.4f}" for value in f(sample_x).tolist())
        print(f"{name:<7} [-2, 0, 2] -> [{values}]")
    ax.axhline(0, color="gray", linewidth=0.5)
    ax.axvline(0, color="gray", linewidth=0.5)
    ax.legend()
    ax.set_title("Activation functions")
    ax.set_xlabel("x")
    ax.set_ylabel("f(x)")
    fig.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/l03_activations.png")
    plt.show()


def main():
    set_seed(0)
    x = torch.randn(5, 3)
    two, one = fold_two_linears(x)
    compare_with_relu(two, one, x)
    plot_activations()


if __name__ == "__main__":
    main()
