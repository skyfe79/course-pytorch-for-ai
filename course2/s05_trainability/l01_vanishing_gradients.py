import torch
from torch import nn

from common.seed import set_seed


def build_mlp(
    depth: int, width: int, activation: type[nn.Module]
) -> nn.Sequential:
    layers = []
    for _ in range(depth):
        layers.extend([nn.Linear(width, width), activation()])
    return nn.Sequential(*layers)


def layer_grad_norms(
    model: nn.Module, x: torch.Tensor, target: torch.Tensor
) -> list[float]:
    model.zero_grad(set_to_none=True)
    loss = nn.MSELoss()(model(x), target)
    loss.backward()
    return [
        layer.weight.grad.norm().item()
        for layer in model.modules()
        if isinstance(layer, nn.Linear)
    ]


def print_norms(title: str, norms: list[float]) -> None:
    print(title)
    for index, norm in enumerate(norms, start=1):
        print(f"layer {index:2d}  grad norm {norm:.3e}")
    print(f"first / last = {norms[0] / norms[-1]:.3e}")


def main() -> None:
    set_seed(0)
    model = build_mlp(20, 64, nn.Sigmoid)
    x = torch.randn(32, 64)
    target = torch.randn(32, 64)
    sigmoid_norms = layer_grad_norms(model, x, target)
    print_norms("sigmoid, depth 20, width 64", sigmoid_norms)


if __name__ == "__main__":
    main()
