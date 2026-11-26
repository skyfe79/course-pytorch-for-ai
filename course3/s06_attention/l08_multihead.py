import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed


class MultiHeadAttention(nn.Module):
    def __init__(self, C, n_heads):
        super().__init__()
        assert C % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = C // n_heads
        self.q_proj = nn.Linear(C, C, bias=False)
        self.k_proj = nn.Linear(C, C, bias=False)
        self.v_proj = nn.Linear(C, C, bias=False)
        self.out_proj = nn.Linear(C, C)

    def split_heads(self, x):
        B, T, C = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def forward(self, x):
        B, T, C = x.shape
        q = self.split_heads(self.q_proj(x))
        k = self.split_heads(self.k_proj(x))
        v = self.split_heads(self.v_proj(x))
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        tril = torch.tril(torch.ones(T, T))
        scores = scores.masked_fill(tril == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        out = weights @ v
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out), weights


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    B, T, C, n_heads = 2, 8, 32, 4
    x = torch.randn(B, T, C)
    mha = MultiHeadAttention(C, n_heads)
    q = mha.q_proj(x)
    q_view = q.view(B, T, n_heads, mha.head_dim)
    q_heads = q_view.transpose(1, 2)
    k_heads = mha.split_heads(mha.k_proj(x))
    v_heads = mha.split_heads(mha.v_proj(x))

    print(f"x shape: {tuple(x.shape)}")
    print(f"head_dim: {mha.head_dim}")
    print(f"q shape: {tuple(q.shape)}")
    print(f"q view shape: {tuple(q_view.shape)}")
    print(f"q heads shape: {tuple(q_heads.shape)}")
    print(f"same storage: {q.data_ptr() == q_heads.data_ptr()}")
    print(f"split is contiguous: {q_heads.is_contiguous()}")
    start = mha.head_dim
    end = 2 * mha.head_dim
    head_equal = torch.equal(q_heads[:, 1], q[:, :, start:end])
    print(f"head 1 equals q[:, :, {start}:{end}]: {head_equal}")
    print(f"k heads shape: {tuple(k_heads.shape)}")
    print(f"v heads shape: {tuple(v_heads.shape)}")

    print()
    y, weights = mha(x)
    print(f"weights shape: {tuple(weights.shape)}")
    print(f"y shape: {tuple(y.shape)}")
    print(f"output shape equals input shape: {y.shape == x.shape}")
    print(f"weights[0, 0]:\n{weights[0, 0].detach()}")
    row_sums = weights.sum(dim=-1)
    rows_equal_one = torch.allclose(row_sums, torch.ones_like(row_sums))
    print(f"all rows sum to 1: {rows_equal_one}")

    merged = torch.randn(B, n_heads, T, mha.head_dim).transpose(1, 2)
    print(f"is contiguous after transpose: {merged.is_contiguous()}")
    try:
        merged.view(B, T, C)
    except RuntimeError as e:
        print("view without contiguous: RuntimeError")
        print(str(e).splitlines()[0])
    merged = merged.contiguous().view(B, T, C)
    print(f"merged shape after contiguous: {tuple(merged.shape)}")

    d = mha.head_dim
    q0 = x @ mha.q_proj.weight[:d].T
    k0 = x @ mha.k_proj.weight[:d].T
    v0 = x @ mha.v_proj.weight[:d].T
    scores0 = q0 @ k0.transpose(-2, -1) / math.sqrt(d)
    tril = torch.tril(torch.ones(T, T))
    scores0 = scores0.masked_fill(tril == 0, float("-inf"))
    weights0 = F.softmax(scores0, dim=-1)
    separate_head = weights0 @ v0
    multihead_head = weights[:, 0] @ mha.split_heads(mha.v_proj(x))[:, 0]
    heads_equal = torch.allclose(separate_head, multihead_head, atol=1e-6)
    print(
        f"head 0 equals a separate head built from weight rows 0:{d}: "
        f"{heads_equal}"
    )


if __name__ == "__main__":
    main()
