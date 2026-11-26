import math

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


class BlockStack(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.pos_emb = nn.Embedding(config.block_size, config.d_model)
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

    def residual_stds(self, idx):
        positions = torch.arange(idx.shape[1])
        x = self.tok_emb(idx) + self.pos_emb(positions)
        stds = [x.std().item()]
        for block in self.blocks:
            x = block(x)
            stds.append(x.std().item())
        logits = self.lm_head(self.ln_f(x))
        return stds, logits.std().item()


def init_weights(module):
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, mean=0.0, std=0.02)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


def scale_residual_proj(model, n_layers):
    std = 0.02 / math.sqrt(2 * n_layers)
    for name, p in model.named_parameters():
        if name.endswith("attn.proj.weight") or name.endswith("mlp.2.weight"):
            nn.init.normal_(p, mean=0.0, std=std)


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


def make_model(config, init):
    set_seed(1337)
    model = BlockStack(config)
    if init in ("std 0.02", "scaled"):
        model.apply(init_weights)
    if init == "scaled":
        scale_residual_proj(model, config.n_layers)
    model.eval()
    return model


def compare_residual_stds(config):
    set_seed(1337)
    idx = torch.randint(0, config.vocab_size, (8, config.block_size))
    results = []
    for init in ("default", "std 0.02", "scaled"):
        model = make_model(config, init)
        with torch.no_grad():
            results.append(model.residual_stds(idx))

    print(f"residual proj std: {0.02 / math.sqrt(2 * config.n_layers):.5f}")
    print(f"{'layer':>5} {'default':>10} {'std 0.02':>10} {'scaled':>10}")
    for i in range(config.n_layers + 1):
        a, b, c = (stds[i] for stds, _ in results)
        print(f"{i:5d} {a:10.4f} {b:10.4f} {c:10.4f}")
    a, b, c = (logit_std for _, logit_std in results)
    print(f"{'logit':>5} {a:10.4f} {b:10.4f} {c:10.4f}")
    a, b, c = (stds[-1] / stds[0] for stds, _ in results)
    L = config.n_layers
    print(
        f"growth (layer {L} / layer 0): default {a:.2f}x, "
        f"std 0.02 {b:.2f}x, scaled {c:.2f}x"
    )


def main():
    set_seed(1337)
    config = ModelConfig()
    check_dropout_modes(config)
    print()
    compare_residual_stds(config)


if __name__ == "__main__":
    main()
