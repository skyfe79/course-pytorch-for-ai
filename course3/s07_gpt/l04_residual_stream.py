import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed


class Block(nn.Module):
    def __init__(self, d, pre_ln):
        super().__init__()
        self.pre_ln = pre_ln
        self.ln = nn.LayerNorm(d)
        self.f = nn.Linear(d, d)

    def forward(self, x):
        if self.pre_ln:
            return x + self.f(self.ln(x))
        return self.ln(x + self.f(x))


def build_stack(d, n_blocks, pre_ln):
    return nn.Sequential(*[Block(d, pre_ln) for _ in range(n_blocks)])


def stream_grad_norms(stack, x, target):
    x = x.clone().requires_grad_()
    y = stack(x)
    y.retain_grad()
    loss = F.mse_loss(y, target)
    loss.backward()
    return x.grad.norm().item(), y.grad.norm().item()


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, sci_mode=False)
    d = 64
    n_blocks = 12
    B, T = 8, 16
    x = torch.randn(B, T, d)
    target = torch.randn(B, T, d)
    print(f"x shape: {tuple(x.shape)}")
    print(f"blocks: {n_blocks}")
    for name, pre_ln in (("pre-ln", True), ("post-ln", False)):
        set_seed(1337)
        stack = build_stack(d, n_blocks, pre_ln)
        input_norm, output_norm = stream_grad_norms(stack, x, target)
        print(f"{name} grad at output: {output_norm:.6f}")
        print(f"{name} grad at input: {input_norm:.6f}")
        print(f"{name} input / output: {input_norm / output_norm:.4f}")


if __name__ == "__main__":
    main()
