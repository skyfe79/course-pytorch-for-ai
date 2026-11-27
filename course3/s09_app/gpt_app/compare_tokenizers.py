import unicodedata

import torch

from common.device import get_device
from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.lm_harness.lm_tools import evaluate_bpc, generate
from s07_gpt.mini_gpt.config import ModelConfig
from s07_gpt.mini_gpt.model import GPT
from s09_app.gpt_app.ko_data import build_stream, load_reviews
from s09_app.gpt_app.train_ko import best_path


MODEL_NAMES = ("ko_syllable", "ko_jamo")
PROMPTS = ("이 영화", "배우들 연기가", "스토리는")
SAMPLE_SEED = 0
TEMPERATURE = 0.8
TOP_K = 20
MAX_NEW_TOKENS = 200


def load_best(name):
    path = best_path(name)
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu")
    model = GPT(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = load_tokenizers()[name]
    print(f"{name}: checkpoint step {ckpt['step']}")
    return model, tok, ckpt


def common_reviews(reviews, tokenizers):
    kept = [
        review for review in reviews
        if all(
            tok.unk_id not in tok.encode(review)
            for tok in tokenizers.values()
        )
    ]
    excluded = len(reviews) - len(kept)
    share = 100 * excluded / len(reviews) if reviews else 0.0
    print(
        f"Val reviews: {len(reviews)} | kept: {len(kept)}"
        f" | excluded: {excluded} ({share:.2f}%)"
    )
    return kept


def sample(model, tok, prompt, device):
    idx = torch.tensor(
        [[tok.bos_id, *tok.encode(prompt)]], dtype=torch.long, device=device
    )
    generator = torch.Generator(device=device).manual_seed(SAMPLE_SEED)
    ids = generate(
        model, idx, MAX_NEW_TOKENS, model.config.block_size,
        temperature=TEMPERATURE, top_k=TOP_K, eos_id=tok.eos_id,
        generator=generator,
    )[0, 1:].tolist()
    if ids and ids[-1] == tok.eos_id:
        ids = ids[:-1]
    return unicodedata.normalize("NFC", tok.decode(ids))


def main():
    set_seed(0)
    loaded = {}
    for name in MODEL_NAMES:
        result = load_best(name)
        if result is None:
            tokenizer = name.removeprefix("ko_")
            print(
                "Missing checkpoint. Run: uv run python -m "
                f"s09_app.gpt_app.train_ko --tokenizer {tokenizer}"
            )
            return
        loaded[name] = result
    tokenizers = {name: result[1] for name, result in loaded.items()}
    reviews = common_reviews(load_reviews("val"), tokenizers)
    if not reviews:
        print("No common validation reviews.")
        return
    n_chars = sum(len(review) + 1 for review in reviews)
    device = get_device()
    print(
        f"{'model':<12} | {'tokens':>8} | {'chars':>8} | {'BPC':>7}"
        f" | {'chars/token':>11} | {'chars/256':>9}"
    )
    for name, (model, tok, _) in loaded.items():
        model.to(device)
        stream = torch.tensor(build_stream(reviews, tok), dtype=torch.long)
        block_size = model.config.block_size
        bpc = evaluate_bpc(
            model, stream.to(device), block_size, n_chars,
            bos_id=tok.bos_id,
        )
        chars_per_token = n_chars / len(stream)
        chars_per_window = chars_per_token * block_size
        print(
            f"{name:<12} | {len(stream):>8} | {n_chars:>8} | {bpc:>7.4f}"
            f" | {chars_per_token:>11.4f} | {chars_per_window:>9.1f}"
        )
    sample_device = torch.device("cpu")
    for model, _, _ in loaded.values():
        model.to(sample_device)
    print(
        f"\nSamples: seed {SAMPLE_SEED} | temperature {TEMPERATURE}"
        f" | top_k {TOP_K} | max_new_tokens {MAX_NEW_TOKENS}"
        f" | device {sample_device}"
    )
    for prompt in PROMPTS:
        print(f"\nPrompt: {prompt}")
        for name, label in (("ko_syllable", "syllable"), ("ko_jamo", "jamo")):
            model, tok, _ = loaded[name]
            text = sample(model, tok, prompt, sample_device)
            print(f"{label + ':':<10}{text}")


if __name__ == "__main__":
    main()
