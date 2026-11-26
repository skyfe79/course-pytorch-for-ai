import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed
from s06_attention.attention_lens.task import (
    N_VALUES,
    TRAIN_SEED,
    VOCAB_SIZE,
    make_batch,
)


class OneLayerAttention(nn.Module):
    def __init__(self, vocab_size, n_out, d_model=32, n_heads=4):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.embed = nn.Embedding(vocab_size, d_model)
        self.query = nn.Linear(d_model, d_model, bias=False)
        self.key = nn.Linear(d_model, d_model, bias=False)
        self.value = nn.Linear(d_model, d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model)
        self.out = nn.Linear(d_model, n_out)

    def split_heads(self, x):
        B, T, C = x.shape
        return x.view(B, T, self.n_heads, self.head_dim).transpose(1, 2)

    def qkv(self, tokens):
        x = self.embed(tokens)
        q = self.split_heads(self.query(x))
        k = self.split_heads(self.key(x))
        v = self.split_heads(self.value(x))
        return q, k, v

    def attend(self, q, k, v):
        T = q.size(-2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.head_dim)
        tril = torch.tril(torch.ones(T, T, device=q.device))
        scores = scores.masked_fill(tril == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return weights @ v, weights

    def merge_heads(self, out):
        B, H, T, D = out.shape
        return out.transpose(1, 2).contiguous().view(B, T, H * D)

    def forward(self, tokens, return_weights=False):
        q, k, v = self.qkv(tokens)
        out, weights = self.attend(q, k, v)
        logits = self.out(self.proj(self.merge_heads(out)))
        if return_weights:
            return logits, weights
        return logits


def main():
    set_seed(TRAIN_SEED)
    generator = torch.Generator().manual_seed(TRAIN_SEED)
    x, _, _ = make_batch(4, generator)
    model = OneLayerAttention(VOCAB_SIZE, N_VALUES)
    with torch.no_grad():
        logits, weights = model(x, return_weights=True)
    print("before training")
    print(f"input shape: {tuple(x.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"weights shape: {tuple(weights.shape)}")
    n_parameters = sum(p.numel() for p in model.parameters())
    print(f"parameters: {n_parameters}")
    row_sums = weights.sum(dim=-1)
    rows_equal_one = torch.allclose(row_sums, torch.ones_like(row_sums))
    print(f"all rows sum to 1: {rows_equal_one}")


if __name__ == "__main__":
    main()
