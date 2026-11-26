import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed
from s07_gpt.l09_course_config import ModelConfig


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.dropout = dropout
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(
            q, k, v,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=True,
        )
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.resid_drop(self.proj(out))


class Block(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )
        self.resid_drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.resid_drop(self.mlp(self.ln2(x)))
        return x


def check_dropout_modes(config):
    block = Block(config.d_model, config.n_heads, config.dropout)
    x = torch.randn(2, 8, config.d_model)
    print(f"dropout: {config.dropout}")

    block.train()
    with torch.no_grad():
        first = block(x)
        second = block(x)
        train_equal = torch.equal(first, second)
        diff = (first - second).abs().max().item()
        print(f"train mode training: {block.training}")
        print(f"train equal: {train_equal}")
        print(f"train max abs diff: {diff:.8e}")

    block.eval()
    with torch.no_grad():
        first = block(x)
        second = block(x)
        eval_equal = torch.equal(first, second)
        diff = (first - second).abs().max().item()
        print(f"eval mode training: {block.training}")
        print(f"eval equal: {eval_equal}")
        print(f"eval max abs diff: {diff:.8e}")

    assert eval_equal is True
    assert train_equal is False
    print("dropout mode check passed")


def main():
    set_seed(1337)
    config = ModelConfig()
    check_dropout_modes(config)


if __name__ == "__main__":
    main()
