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


def print_derivative_table() -> None:
    x = torch.linspace(-6, 6, 13, requires_grad=True)
    activations = {
        "sigmoid": torch.sigmoid,
        "tanh": torch.tanh,
        "relu": torch.relu,
    }
    derivatives = {}
    print("\nactivation derivatives")
    print(f"{'x':>8}" + "".join(f"{value:9.4f}" for value in x.tolist()))
    for name, act in activations.items():
        (g,) = torch.autograd.grad(act(x).sum(), x)
        derivatives[name] = g
        print(f"{name:>8}" + "".join(f"{value:9.4f}" for value in g.tolist()))

    sigmoid_derivative = derivatives["sigmoid"]
    max_index = sigmoid_derivative.argmax().item()
    print(
        f"sigmoid derivative max = {sigmoid_derivative[max_index].item():.4f}"
        f" at x = {x[max_index].item():.1f}"
    )
    print(
        f"sigmoid derivative at x = 5: "
        f"{sigmoid_derivative[x == 5].item():.4f}"
    )


def print_comparison(
    sigmoid_norms: list[float], relu_norms: list[float]
) -> None:
    print("\ngradient comparison, depth 20, width 64")
    print(f"{'layer':>5} | {'sigmoid':>12} | {'relu':>12}")
    for index, (sigmoid_norm, relu_norm) in enumerate(
        zip(sigmoid_norms, relu_norms), start=1
    ):
        print(f"{index:5d} | {sigmoid_norm:12.3e} | {relu_norm:12.3e}")
    print(f"relu first / last = {relu_norms[0] / relu_norms[-1]:.3e}")


def main() -> None:
    set_seed(0)
    model = build_mlp(20, 64, nn.Sigmoid)
    x = torch.randn(32, 64)
    target = torch.randn(32, 64)
    sigmoid_norms = layer_grad_norms(model, x, target)
    print_norms("sigmoid, depth 20, width 64", sigmoid_norms)

    print_derivative_table()

    set_seed(0)
    relu_model = build_mlp(20, 64, nn.ReLU)
    relu_norms = layer_grad_norms(relu_model, x, target)
    print_comparison(sigmoid_norms, relu_norms)


if __name__ == "__main__":
    main()
