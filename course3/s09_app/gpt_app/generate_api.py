import unicodedata

import torch
import torch.nn.functional as F

from s03_tokenizers.workbench.char_tokenizer import CharTokenizer
from s05_lm.lm_harness.lm_tools import generate as generate_uncached
from s07_gpt.mini_gpt.config import ModelConfig
from s07_gpt.mini_gpt.model import GPT
from s08_speed.l06_kv_cache import decode_step, prefill
from s09_app.gpt_app.export import INFER_PATHS
from s09_app.gpt_app.knobs import DEFAULTS


DEVICE = "cpu"
SEED = 0
PROMPTS = {"en": "ROMEO:", "ko": "이 영화"}
LONG_NEW_TOKENS = 300


def load_model(ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location="cpu")
    model = GPT(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    model.to(device)
    tokenizer = CharTokenizer.load(ckpt["tokenizer_path"])
    tokenizer.uses_bos_eos = ckpt["uses_bos_eos"]
    return model, tokenizer


def encode_prompt(tokenizer, prompt, device):
    ids = tokenizer.encode(prompt or ("" if tokenizer.uses_bos_eos else "\n"))
    if tokenizer.uses_bos_eos:
        ids = [tokenizer.bos_id] + ids
    return torch.tensor([ids], dtype=torch.long, device=device)


def sample_next(logits, temperature, top_k, generator):
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("inf")
    probs = F.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1, generator=generator)


@torch.no_grad()
def generate_ids(
    model, tokenizer, prompt_ids, max_new_tokens, temperature, top_k,
    generator=None,
):
    ids = prompt_ids
    block_size = model.config.block_size
    eos_id = tokenizer.eos_id if tokenizer.uses_bos_eos else None
    logits, cache = prefill(model, ids[:, -block_size:])
    for _ in range(max_new_tokens):
        nxt = sample_next(logits, temperature, top_k, generator)
        ids = torch.cat((ids, nxt), dim=1)
        if eos_id is not None and nxt.item() == eos_id:
            break
        position = cache[0][0].size(2)
        if position < block_size:
            logits, cache = decode_step(model, nxt, position, cache)
        else:
            logits, cache = prefill(model, ids[:, -block_size:])
    return ids


@torch.no_grad()
def generate(
    model, tokenizer, prompt, max_new_tokens, temperature, top_k, seed=None,
):
    device = next(model.parameters()).device
    prompt_ids = encode_prompt(tokenizer, prompt, device)
    generator = None
    if seed is not None:
        generator = torch.Generator(device=device).manual_seed(seed)
    ids = generate_ids(
        model, tokenizer, prompt_ids, max_new_tokens, temperature, top_k,
        generator,
    )[0, prompt_ids.size(1):].tolist()
    if tokenizer.uses_bos_eos and ids and ids[-1] == tokenizer.eos_id:
        ids = ids[:-1]
    return unicodedata.normalize("NFC", prompt + tokenizer.decode(ids))


def compare_tokens(
    name, model, tokenizer, prompt, max_new_tokens, temperature, top_k,
):
    device = next(model.parameters()).device
    prompt_ids = encode_prompt(tokenizer, prompt, device)
    cached = generate_ids(
        model, tokenizer, prompt_ids, max_new_tokens, temperature, top_k,
        torch.Generator(device=device).manual_seed(SEED),
    )
    eos_id = tokenizer.eos_id if tokenizer.uses_bos_eos else None
    uncached = generate_uncached(
        model, prompt_ids, max_new_tokens, model.config.block_size,
        temperature=temperature, top_k=top_k, eos_id=eos_id,
        generator=torch.Generator(device=device).manual_seed(SEED),
    )
    count = cached.size(1) - prompt_ids.size(1)
    print(
        f"{name}: tokens {count} | "
        f"same tokens: {torch.equal(cached, uncached)}"
    )


def main():
    if any(not path.exists() for path in INFER_PATHS.values()):
        print(
            "Missing inference checkpoint. Run first: "
            "uv run python -m s09_app.gpt_app.export"
        )
        return
    print(f"device: {DEVICE} | seed: {SEED}")
    for language, prompt in PROMPTS.items():
        model, tokenizer = load_model(INFER_PATHS[language], DEVICE)
        settings = {
            key: DEFAULTS[language][key]
            for key in ("max_new_tokens", "temperature", "top_k")
        }
        print(f"\n{language}: prompt {prompt!r} | {settings}")
        print(generate(model, tokenizer, prompt, **settings, seed=SEED))
        compare_tokens(language, model, tokenizer, prompt, **settings)
        if language == "en":
            long_settings = dict(settings, max_new_tokens=LONG_NEW_TOKENS)
            name = f"en long (block_size {model.config.block_size})"
            compare_tokens(name, model, tokenizer, prompt, **long_settings)


if __name__ == "__main__":
    main()
