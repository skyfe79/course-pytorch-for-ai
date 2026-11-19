import math
from collections.abc import Callable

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


def normal_small_std(m: nn.Linear) -> float:
    return 0.01


def normal_large_std(m: nn.Linear) -> float:
    return 1.0


def xavier_std(m: nn.Linear) -> float:
    return math.sqrt(2 / (m.in_features + m.out_features))


def he_std(m: nn.Linear) -> float:
    return math.sqrt(2 / m.in_features)


INIT_STDS: dict[str, Callable[[nn.Linear], float]] = {
    "normal 0.01": normal_small_std,
    "normal 1.0": normal_large_std,
    "xavier": xavier_std,
    "he": he_std,
}
SELECTED_LAYERS = (1, 2, 5, 10, 15, 20)


def init_normal(
    model: nn.Module, std_fn: Callable[[nn.Linear], float]
) -> None:
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, nn.Linear):
                m.weight.normal_(0, std_fn(m))
                m.bias.zero_()


def layer_variances(model: nn.Sequential, x: torch.Tensor) -> list[float]:
    variances = []
    with torch.no_grad():
        for layer in model:
            x = layer(x)
            if isinstance(layer, (nn.Tanh, nn.ReLU)):
                variances.append(x.var().item())
    return variances


def print_variance_header() -> None:
    print(f"{'init':<12}" + "".join(
        f"{'L' + str(index):>10}" for index in SELECTED_LAYERS
    ))


def print_variance_row(name: str, variances: list[float]) -> None:
    print(f"{name:<12}" + "".join(
        f"{variances[index - 1]:10.2e}" for index in SELECTED_LAYERS
    ))


def main() -> None:
    set_seed(0)
    depth, width = 20, 256
    x = torch.randn(1000, width)

    for activation in (nn.Tanh, nn.ReLU):
        name = activation.__name__.lower()
        print(
            f"\n{name}, depth {depth}, width {width}, "
            f"input var {x.var().item():.2f}"
        )
        print_variance_header()
        for init_name, std_fn in INIT_STDS.items():
            set_seed(0)
            model = build_mlp(depth, width, activation)
            init_normal(model, std_fn)
            print_variance_row(init_name, layer_variances(model, x))


if __name__ == "__main__":
    main()
