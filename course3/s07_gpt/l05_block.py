import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Block(nn.Module):
    def __init__(self, d_model, n_heads):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


def check_stack(d_model, n_heads, x):
    blocks = nn.Sequential(*[Block(d_model, n_heads) for _ in range(6)])
    y = blocks(x)
    assert y.shape == x.shape
    print(f"blocks: {len(blocks)}")
    print(f"stack output shape: {tuple(y.shape)}")
    print("shape check passed")


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, sci_mode=False)
    B, T, d_model, n_heads = 2, 8, 64, 4
    x = torch.randn(B, T, d_model)
    block = Block(d_model, n_heads)
    y = block(x)
    print(f"x shape: {tuple(x.shape)}")
    print(f"y shape: {tuple(y.shape)}")
    print(f"same shape: {y.shape == x.shape}")
    with torch.no_grad():
        print(f"mlp hidden shape: {tuple(block.mlp[0](x).shape)}")
        h = x + block.attn(block.ln1(x))
        out = h + block.mlp(block.ln2(h))
        print(
            "two residual lines equal block(x): "
            f"{torch.allclose(out, y, atol=1e-6)}"
        )
    print()
    check_stack(d_model, n_heads, x)


if __name__ == "__main__":
    main()
