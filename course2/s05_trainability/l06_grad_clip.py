import torch
import torch.nn.functional as F
from torch import nn

from common.seed import set_seed


def total_grad_norm(parameters):
    return torch.norm(
        torch.stack([p.grad.norm(2) for p in parameters if p.grad is not None]), 2
    )


def main() -> None:
    set_seed(0)
    model = nn.Linear(4, 1, dtype=torch.float64)
    x_small = torch.randn(8, 4, dtype=torch.float64)
    x_big = x_small * 100
    y = torch.randn(8, 1, dtype=torch.float64)

    for name, x in (("small", x_small), ("big", x_big)):
        model.zero_grad()
        loss = F.mse_loss(model(x), y)
        loss.backward()
        print(f"{name} input total norm: {total_grad_norm(model.parameters()):.4f}")

    model.zero_grad()
    loss = F.mse_loss(model(x_big), y)
    loss.backward()
    grads = [p.grad.clone() for p in model.parameters()]
    norm_before = total_grad_norm(model.parameters())
    max_norm = 1.0
    before = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_norm)
    print(f"before clipping total norm: {before:.4f}")
    print(f"after clipping total norm: {total_grad_norm(model.parameters()):.4f}")
    print(f"{torch.allclose(before, norm_before)=}")

    coef = torch.clamp(max_norm / (before + 1e-6), max=1.0)
    for g, p in zip(grads, model.parameters()):
        torch.testing.assert_close(g * coef, p.grad)
    print("assert_close passed: manual clipping matches clip_grad_norm_")
    print(f"clipping coefficient: {coef:.6f}")


if __name__ == "__main__":
    main()
