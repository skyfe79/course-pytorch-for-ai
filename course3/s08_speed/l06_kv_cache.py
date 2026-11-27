from pathlib import Path

import torch
import torch.nn.functional as F

from common.seed import set_seed
from s07_gpt.mini_gpt.config import ModelConfig, load_tokenizer
from s07_gpt.mini_gpt.model import GPT


BEST_PATH = Path("checkpoints/s07_gpt/mini_gpt/gpt_best.pt")
PROMPT = "ROMEO:"


def split_heads(t, n_heads):
    B, T, C = t.shape
    return t.view(B, T, n_heads, C // n_heads).transpose(1, 2)


def attend(attn, x):
    B, T, C = x.shape
    q, k, v = attn.qkv(x).chunk(3, dim=-1)
    q = split_heads(q, attn.n_heads)
    k = split_heads(k, attn.n_heads)
    v = split_heads(v, attn.n_heads)
    out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out = out.transpose(1, 2).contiguous().view(B, T, C)
    return attn.proj(out), (k, v)


def block_step(block, x):
    h, kv = attend(block.attn, block.ln1(x))
    x = x + h
    x = x + block.mlp(block.ln2(x))
    return x, kv


def embed(model, idx, start):
    positions = torch.arange(
        start, start + idx.size(1), device=idx.device
    )
    return model.tok_emb(idx) + model.pos_emb(positions)


@torch.no_grad()
def prefill(model, prompt_ids):
    x = embed(model, prompt_ids, 0)
    cache = []
    for block in model.blocks:
        x, kv = block_step(block, x)
        cache.append(kv)
    logits = model.lm_head(model.ln_f(x))
    return logits[:, -1], cache


def load_model():
    ckpt = torch.load(BEST_PATH, map_location="cpu")
    config = ModelConfig(**ckpt["config"])
    model = GPT(config)
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, config


def show_prefill(model, tok):
    prompt_ids = torch.tensor([tok.encode(PROMPT)], dtype=torch.long)
    logits, cache = prefill(model, prompt_ids)
    print(f"prompt {PROMPT!r} | tokens {prompt_ids.size(1)}")
    print(f"layers in cache: {len(cache)}")
    for i, (k, v) in enumerate(cache):
        print(f"layer {i}: k {tuple(k.shape)} | v {tuple(v.shape)}")
    print(f"last logits: {tuple(logits.shape)}")
    return prompt_ids


@torch.no_grad()
def main():
    set_seed(0)
    model, _ = load_model()
    tok = load_tokenizer()
    print("prefill")
    show_prefill(model, tok)


if __name__ == "__main__":
    main()
