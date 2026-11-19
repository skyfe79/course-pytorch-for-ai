from collections.abc import Callable

import torch
from torch import nn
from torch.utils.hooks import RemovableHandle

from common.seed import set_seed
from s05_trainability.l02_init_from_variance import build_mlp


def main() -> None:
    set_seed(0)
    model = build_mlp(6, 32, nn.Tanh)
    x = torch.randn(64, 32)
    records: dict[str, torch.Tensor] = {}
    grad_records: dict[str, torch.Tensor] = {}

    def make_forward_hook(
        name: str,
    ) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
        def hook(
            module: nn.Module,
            args: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            records[name] = output.detach().cpu()
            if output.requires_grad:
                def record_gradient(grad: torch.Tensor) -> None:
                    grad_records[name] = grad.detach().cpu()

                output.register_hook(record_gradient)

        return hook

    activation_layers = [layer for layer in model if isinstance(layer, nn.Tanh)]
    handles: list[RemovableHandle] = []
    for index, layer in enumerate(activation_layers, start=1):
        name = f"tanh{index}"
        handle = layer.register_forward_hook(make_forward_hook(name))
        handles.append(handle)

    model(x)
    print("Activations")
    for name, activation in records.items():
        print(
            f"{name}  shape {tuple(activation.shape)}"
            f"  mean {activation.mean().item():.4f}"
            f"  std {activation.std().item():.4f}"
        )

    loss = model(x).pow(2).mean()
    loss.backward()
    print("\nGradients")
    for name, gradient in grad_records.items():
        print(f"{name}  grad norm {gradient.norm().item():.2e}")


if __name__ == "__main__":
    main()
