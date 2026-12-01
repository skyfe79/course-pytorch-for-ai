from pathlib import Path

import torch
import torch.nn.functional as F

from common.seed import set_seed
from s07_gpt.mini_gpt.config import ModelConfig, load_tokenizer
from s07_gpt.mini_gpt.model import GPT


BEST_PATH = Path("checkpoints/s07_gpt/mini_gpt/gpt_best.pt")
PROMPT = "ROMEO:"
NEW_TOKENS = 60
TEMPERATURE = 0.8
SHOW_STEPS = 5
LIMIT_NEW_TOKENS = 300
RTOL = 1e-4
ATOL = 1e-5


def show_one_query_mask():
    set_seed(0)
    q = torch.randn(1, 1, 1, 8)
    k = torch.randn(1, 1, 4, 8)
    v = torch.randn(1, 1, 4, 8)
    out_causal = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    out_full = F.scaled_dot_product_attention(q, k, v)
    print(
        f"causal equals first value: "
        f"{torch.allclose(out_causal, v[..., :1, :])}"
    )
    print(
        f"causal equals full attention: "
        f"{torch.allclose(out_causal, out_full)}"
    )


def split_heads(t, n_heads):
    B, T, C = t.shape
    return t.view(B, T, n_heads, C // n_heads).transpose(1, 2)


def attend(attn, x, past=None, is_causal=None):
    B, T, C = x.shape
    q, k, v = attn.qkv(x).chunk(3, dim=-1)
    q = split_heads(q, attn.n_heads)
    k = split_heads(k, attn.n_heads)
    v = split_heads(v, attn.n_heads)
    if past is not None:
        k = torch.cat([past[0], k], dim=2)
        v = torch.cat([past[1], v], dim=2)
    if is_causal is None:
        is_causal = past is None
    out = F.scaled_dot_product_attention(q, k, v, is_causal=is_causal)
    out = out.transpose(1, 2).contiguous().view(B, T, C)
    return attn.proj(out), (k, v)


def block_step(block, x, past=None, is_causal=None):
    h, kv = attend(block.attn, block.ln1(x), past, is_causal=is_causal)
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
def decode_step(model, token_id, position, cache, causal_decode=False):
    x = embed(model, token_id, position)
    for i, block in enumerate(model.blocks):
        x, cache[i] = block_step(
            block, x, cache[i], is_causal=causal_decode
        )
    logits = model.lm_head(model.ln_f(x))
    return logits[:, -1], cache


def sample_next(logits, generator):
    return torch.multinomial(
        F.softmax(logits / TEMPERATURE, dim=-1), 1, generator=generator
    )


@torch.no_grad()
def generate_cached(
    model, prompt_ids, new_tokens, generator, mode="stop", verbose=True,
    stats=None,
):
    block_size = model.config.block_size
    logits, cache = prefill(model, prompt_ids)
    ids = [prompt_ids]
    cache_steps = 0
    recompute_steps = 0
    for step in range(new_tokens):
        if cache is None or cache[0][0].size(2) >= block_size:
            if mode == "stop":
                break
            cache = None
            window = torch.cat(ids, dim=1)[:, -block_size:]
            logits = model(window)[:, -1]
            recompute_steps += 1
        next_id = sample_next(logits, generator)
        position = prompt_ids.size(1) + step
        if cache is not None:
            logits, cache = decode_step(model, next_id, position, cache)
            cache_steps += 1
        ids.append(next_id)
        if verbose and (step < SHOW_STEPS or step == new_tokens - 1):
            print(
                f"step {step + 1:2d} | position {position:3d} | "
                f"cache tokens {cache[0][0].size(2) if cache is not None else 0:3d}"
            )
    if stats is not None:
        stats.update(
            cache_steps=cache_steps, recompute_steps=recompute_steps
        )
    return torch.cat(ids, dim=1), cache


def show_block_size_limit(model, prompt_ids):
    print(f"\nblock size limit: {model.config.block_size}")
    for mode in ("stop", "recompute"):
        generator = torch.Generator().manual_seed(0)
        stats = {}
        ids, _ = generate_cached(
            model, prompt_ids, LIMIT_NEW_TOKENS, generator,
            mode=mode, verbose=False, stats=stats,
        )
        generated_tokens = ids.size(1) - prompt_ids.size(1)
        print(
            f"{mode}: generated tokens {generated_tokens} | "
            f"total length {ids.size(1)}"
        )
        if mode == "recompute":
            print(
                f"cache steps {stats['cache_steps']} | "
                f"recompute steps {stats['recompute_steps']}"
            )


@torch.no_grad()
def check_logits(model, ids, prompt_len, causal_decode=False):
    model.eval()
    full_logits = model(ids)
    logits, cache = prefill(model, ids[:, :prompt_len])
    checked_steps = 0
    for t in range(prompt_len, ids.size(1)):
        torch.testing.assert_close(
            logits, full_logits[:, t - 1], rtol=RTOL, atol=ATOL
        )
        checked_steps += 1
        logits, cache = decode_step(
            model, ids[:, t : t + 1], t, cache,
            causal_decode=causal_decode,
        )
    torch.testing.assert_close(
        logits, full_logits[:, -1], rtol=RTOL, atol=ATOL
    )
    return checked_steps + 1


def show_logit_check(model, ids, prompt_len):
    print("\ncached vs uncached logits")
    checked_steps = check_logits(model, ids, prompt_len)
    print(
        f"PASS: {checked_steps} checked steps | "
        f"rtol={RTOL:g} | atol={ATOL:g}"
    )
    try:
        check_logits(model, ids, prompt_len, causal_decode=True)
    except AssertionError as error:
        print("old causal decode: expected failure")
        lines = [line for line in str(error).splitlines() if line.strip()]
        for line in lines[:2]:
            print(line)


@torch.no_grad()
def main():
    set_seed(0)
    print("one-query causal mask")
    show_one_query_mask()
    model, _ = load_model()
    tok = load_tokenizer()
    print("\nprefill")
    prompt_ids = show_prefill(model, tok)
    print("\ndecode")
    generator = torch.Generator().manual_seed(0)
    ids, cache = generate_cached(model, prompt_ids, NEW_TOKENS, generator)
    print("\ngenerated with the cache")
    print(tok.decode(ids[0].tolist()))
    prompt_tokens = prompt_ids.size(1)
    cache_tokens = cache[0][0].size(2)
    print(
        f"cache tokens = prompt + generated: "
        f"{prompt_tokens} + {NEW_TOKENS} = {cache_tokens}"
    )
    assert cache_tokens == prompt_tokens + NEW_TOKENS

    show_block_size_limit(model, prompt_ids)

    show_logit_check(model, ids, prompt_tokens)


if __name__ == "__main__":
    main()
