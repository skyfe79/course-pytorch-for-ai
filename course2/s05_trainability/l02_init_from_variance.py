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


def init_with_nn_init(model: nn.Module, kind: str) -> None:
    for m in model.modules():
        if isinstance(m, nn.Linear):
            if kind == "xavier":
                nn.init.xavier_normal_(m.weight)
            elif kind == "he":
                nn.init.kaiming_normal_(
                    m.weight, mode="fan_in", nonlinearity="relu"
                )
            else:
                raise ValueError(f"Unknown init kind: {kind}")
            nn.init.zeros_(m.bias)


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

    print("\nnn.init (xavier: tanh, he: relu)")
    for kind, activation in (("xavier", nn.Tanh), ("he", nn.ReLU)):
        set_seed(0)
        model = build_mlp(depth, width, activation)
        init_with_nn_init(model, kind)
        first_linear = model[0]
        expected = INIT_STDS[kind](first_linear)
        print(
            f"{kind:<7} measured std {first_linear.weight.std().item():.4f}"
            f"  expected {expected:.4f}"
        )
        print_variance_header()
        print_variance_row(kind, layer_variances(model, x))

    set_seed(0)
    model = build_mlp(depth, width, nn.ReLU)
    first_linear = model[0]
    print("\ndefault nn.Linear (relu)")
    print(
        f"default measured std {first_linear.weight.std().item():.4f}"
        f"  he expected {he_std(first_linear):.4f}"
    )
    print_variance_header()
    print_variance_row("default", layer_variances(model, x))


if __name__ == "__main__":
    main()
