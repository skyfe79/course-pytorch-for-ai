import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common.plotting import save_figure
from common.seed import set_seed
from s07_gpt.l05_block import Block


def count_params(block):
    d = block.attn.qkv.in_features
    attn_n = sum(p.numel() for p in block.attn.parameters())
    mlp_n = sum(p.numel() for p in block.mlp.parameters())
    attn_weights = 4 * d * d
    mlp_weights = 8 * d * d
    print(f"Attention parameters: {attn_n}")
    print(f"MLP parameters: {mlp_n}")
    print(f"Attention weights (4*d*d): {attn_weights}")
    print(f"MLP weights (8*d*d): {mlp_weights}")
    print(f"Attention biases: {attn_n - attn_weights}")
    print(f"MLP biases: {mlp_n - mlp_weights}")
    print(f"MLP weight share (of 12*d*d): {mlp_weights / (12 * d * d):.4f}")
    print(f"MLP parameter share (with biases): {mlp_n / (attn_n + mlp_n):.4f}")


def show_activation_table():
    print()
    print(
        f"{'x':>6} {'GELU':>12} {'GELU slope':>12} "
        f"{'ReLU':>12} {'ReLU slope':>12}"
    )
    for value in [-1.0, 0.0, 0.5]:
        x = torch.tensor(value, requires_grad=True)
        gelu = F.gelu(x)
        relu = F.relu(x)
        gelu_slope = torch.autograd.grad(gelu, x)[0]
        relu_slope = torch.autograd.grad(relu, x)[0]
        print(
            f"{value:6.1f} {gelu.item():12.4f} {gelu_slope.item():12.4f} "
            f"{relu.item():12.4f} {relu_slope.item():12.4f}"
        )


def plot_activations():
    x = torch.linspace(-3, 3, 200)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(x, F.gelu(x), label="GELU")
    ax.plot(x, F.relu(x), label="ReLU")
    ax.set_xlabel("Input x")
    ax.set_ylabel("Activation value")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.axhline(0, color="black", linewidth=0.5)
    fig.tight_layout()
    path = save_figure(fig, "outputs/s07_gpt/l06_mlp.png")
    print(f"\nSaved figure: {path}")


def main():
    set_seed(1337)
    d_model = 192
    n_heads = 6
    block = Block(d_model, n_heads)
    print(f"d_model: {d_model}, n_heads: {n_heads}")
    print(f"MLP width: {d_model} -> {block.mlp[0].out_features} -> {d_model}")
    count_params(block)
    show_activation_table()
    plot_activations()


if __name__ == "__main__":
    main()
