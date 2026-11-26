import torch
import torch.nn as nn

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

    def split_heads(self, x):
        B, T, C = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)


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


if __name__ == "__main__":
    main()
