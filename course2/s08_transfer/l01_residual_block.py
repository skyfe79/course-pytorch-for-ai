import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from common.plotting import save_figure
from common.seed import set_seed


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x + self.block(x)
        return torch.relu(out)


class PlainBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu(self.block(x))


def check_shapes() -> None:
    set_seed(0)
    model = ResidualBlock(16)
    x = torch.zeros(1, 16, 8, 8)
    out = model(x)
    print(f"input shape: {tuple(x.shape)}")
    print(f"output shape: {tuple(out.shape)}")
    print(f"shapes equal: {x.shape == out.shape}")


def show_shape_mismatch() -> None:
    branch = nn.Sequential(
        nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(32),
    )
    x = torch.zeros(1, 16, 8, 8)
    out = branch(x)
    print(f"input shape: {tuple(x.shape)}")
    print(f"branch output shape: {tuple(out.shape)}")
    try:
        x + branch(x)
    except RuntimeError as error:
        print(f"RuntimeError: {error}")


def show_torchvision_downsample() -> None:
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    print(f"layer1[0].downsample: {model.layer1[0].downsample}")
    print("layer2[0].downsample:")
    print(model.layer2[0].downsample)


def build_deep(
    depth: int, residual: bool, channels: int = 16
) -> nn.Sequential:
    block_cls = ResidualBlock if residual else PlainBlock
    return nn.Sequential(
        nn.Conv2d(3, channels, 3, padding=1),
        *[block_cls(channels) for _ in range(depth)],
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(channels, 10),
    )


def layer_grad_norms(
    model: nn.Sequential, x: torch.Tensor, y: torch.Tensor
) -> list[float]:
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    return [
        module.block[0].weight.grad.norm().item()
        for module in model
        if isinstance(module, (PlainBlock, ResidualBlock))
    ]


def compare(depth: int) -> tuple[list[float], list[float]]:
    set_seed(1)
    x = torch.randn(32, 3, 32, 32)
    y = torch.randint(0, 10, (32,))

    set_seed(0)
    plain_model = build_deep(depth, residual=False)
    plain_norms = layer_grad_norms(plain_model, x, y)

    set_seed(0)
    residual_model = build_deep(depth, residual=True)
    residual_norms = layer_grad_norms(residual_model, x, y)
    return plain_norms, residual_norms


def print_table(plain: list[float], residual: list[float]) -> None:
    print("block |        plain |     residual")
    for i, (p, r) in enumerate(zip(plain, residual), start=1):
        print(f"{i:5d} | {p:12.3e} | {r:12.3e}")
    print(f"plain    first / last = {plain[0] / plain[-1]:.3e}")
    print(f"residual first / last = {residual[0] / residual[-1]:.3e}")


def plot_norms(
    plain: list[float],
    residual: list[float],
    depth: int,
    out_path: str | Path,
) -> None:
    x = list(range(1, depth + 1))
    fig, ax = plt.subplots()
    ax.plot(x, plain, marker="o", label="plain")
    ax.plot(x, residual, marker="o", label="residual (x + F(x))")
    ax.set_yscale("log")
    ax.set_xlabel("block (front → back)")
    ax.set_ylabel("grad norm of first conv weight")
    ax.set_title(f"depth {depth}: per-block gradient norm")
    ax.legend()
    save_figure(fig, out_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth", type=int, default=25)
    args = parser.parse_args()
    if args.depth < 2:
        parser.error("--depth must be >= 2")

    check_shapes()
    print()
    show_shape_mismatch()
    print()
    show_torchvision_downsample()
    print()
    depth = args.depth
    print(
        f"gradient norms, depth {depth} blocks ({2 * depth} conv layers), "
        "batch 32, seed 0"
    )
    plain, residual = compare(depth)
    print_table(plain, residual)
    out_path = "outputs/s08_transfer/residual_grad_norms.png"
    plot_norms(plain, residual, depth, out_path)
    print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
