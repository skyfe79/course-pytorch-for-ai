import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import TrainConfig, make_config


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


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.block_size, config.d_model)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList(
            [
                Block(config.d_model, config.n_heads, config.dropout)
                for _ in range(config.n_layers)
            ]
        )
        self.ln_f = nn.LayerNorm(config.d_model)
        self.lm_head = nn.Linear(
            config.d_model, config.vocab_size, bias=False
        )
        self.lm_head.weight = self.tok_emb.weight
        self.apply(init_weights)
        self._scale_residual_proj()

    def _scale_residual_proj(self):
        std = 0.02 / math.sqrt(2 * self.config.n_layers)
        for block in self.blocks:
            nn.init.normal_(block.attn.proj.weight, mean=0.0, std=std)
            nn.init.normal_(block.mlp[2].weight, mean=0.0, std=std)

    def forward(self, idx):
        B, T = idx.shape
        if T > self.config.block_size:
            raise ValueError(
                f"sequence length {T} exceeds "
                f"block_size {self.config.block_size}"
            )
        positions = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(positions))
        for block in self.blocks:
            x = block(x)
        logits = self.lm_head(self.ln_f(x))
        return logits


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def check_shapes(model, config):
    idx = torch.randint(0, config.vocab_size, (4, 16))
    with torch.no_grad():
        logits = model(idx)
    print(f"input shape: {tuple(idx.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"parameters: {count_params(model):,}")
    print(f"tied: {model.lm_head.weight is model.tok_emb.weight}")

    try:
        model(torch.zeros(1, config.block_size + 1, dtype=torch.long))
    except ValueError as error:
        print(f"ValueError: {error}")


def check_initial_loss(model, config):
    _, val, _ = load_stream("en_char", "val")
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(
        val, TrainConfig().batch_size, config.block_size, generator
    )
    with torch.no_grad():
        logits = model(x)
    V = config.vocab_size
    loss = F.cross_entropy(logits.view(-1, V), y.view(-1))
    mean_max_prob = logits.softmax(dim=-1).max(dim=-1).values.mean()
    print(f"initial loss: {loss:.4f}")
    print(f"ln(V) = ln({V}): {math.log(V):.4f}")
    print(f"loss - ln(V): {loss - math.log(V):+.4f}")
    print(f"logits std: {logits.std():.4f}")
    print(
        f"mean max prob: {mean_max_prob:.4f} "
        f"(uniform 1/V: {1 / V:.4f})"
    )
    assert abs(loss - math.log(V)) < 0.1
    print("initial loss check passed")


def main():
    set_seed(1337)
    config = make_config()
    model = GPT(config)
    model.eval()
    check_shapes(model, config)
    print()
    check_initial_loss(model, config)


if __name__ == "__main__":
    main()
