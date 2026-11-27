import statistics
import unicodedata

import torch

from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import generate
from s07_gpt.mini_gpt.config import load_tokenizer
from s08_speed.l06_kv_cache import BEST_PATH, PROMPT, load_model
from s09_app.gpt_app.compare_tokenizers import load_best
from s09_app.gpt_app.eval_sheet import (
    REPEAT_COUNT, REPEAT_NGRAM, is_broken, is_repeated, prompt_ids,
)


TEMPERATURES = (0.6, 0.8, 1.0)
TOP_KS = (5, 20, 50)
N_SAMPLES = 10
MAX_NEW_TOKENS = 200
LENGTH_SETTINGS = ((0.8, 20), (1.0, 20))
DEFAULTS = {
    "en": {
        "model": "en_char", "temperature": 1.0,
        "top_k": 20, "max_new_tokens": 200,
    },
    "ko": {
        "model": "ko_syllable", "temperature": 0.8,
        "top_k": 20, "max_new_tokens": 200,
    },
}


def load_rows():
    if not BEST_PATH.exists():
        print(
            "Missing checkpoint. Train first: uv run python -m "
            "s07_gpt.mini_gpt.train"
        )
        return None
    model, _ = load_model()
    rows = {
        "en_char": {
            "model": model.cpu().eval(), "tok": load_tokenizer(),
            "bos_id": None, "eos_id": None,
        },
    }
    for name in ("ko_syllable", "ko_jamo"):
        result = load_best(name)
        if result is None:
            tokenizer = name.removeprefix("ko_")
            print(
                "Missing checkpoint. Train first: uv run python -m "
                f"s09_app.gpt_app.train_ko --tokenizer {tokenizer}"
            )
            return None
        model, tok, _ = result
        rows[name] = {
            "model": model.cpu().eval(), "tok": tok,
            "bos_id": tok.bos_id, "eos_id": tok.eos_id,
        }
    for row in rows.values():
        row["prompt"] = prompt_ids(row)
    return rows


def kept_by_top_k(logits, k):
    probs = logits.softmax(dim=-1)
    filtered = logits.clone()
    v, _ = torch.topk(filtered, min(k, filtered.size(-1)))
    filtered[filtered < v[..., [-1]]] = -float("inf")
    kept = torch.isfinite(filtered)
    return kept.sum().item(), probs[kept].sum().item()


@torch.no_grad()
def print_candidates(name, row):
    model = row["model"]
    prompt = row["prompt"][:, -model.config.block_size:]
    logits = model(prompt)[:, -1, :]
    vocab_size = logits.size(-1)
    print(f"\n{name}: V={vocab_size} | first step | temperature 1.0")
    print("k | k/V % | candidates kept | original probability mass %")
    for k in TOP_KS:
        n_kept, mass = kept_by_top_k(logits, k)
        print(
            f"{k:2d} | {100 * k / vocab_size:5.2f} | "
            f"{n_kept:15d} | {100 * mass:27.2f}"
        )


def draw_sample(row, temperature, top_k, seed):
    model = row["model"]
    prompt = row["prompt"]
    generator = torch.Generator().manual_seed(seed)
    ids = generate(
        model, prompt, MAX_NEW_TOKENS, model.config.block_size,
        temperature=temperature, top_k=top_k, eos_id=row["eos_id"],
        generator=generator,
    )[0, prompt.size(1):].tolist()
    text_ids = ids[:-1] if ids and ids[-1] == row["eos_id"] else ids
    text = unicodedata.normalize("NFC", row["tok"].decode(text_ids))
    return ids, text


def sample_grid(name, row):
    results = []
    for temperature in TEMPERATURES:
        for top_k in TOP_KS:
            repeats = broken = 0
            example = ""
            for seed in range(N_SAMPLES):
                _, text = draw_sample(row, temperature, top_k, seed)
                repeats += int(is_repeated(text))
                broken += int(is_broken(text))
                if seed == 0:
                    example = text
            results.append((
                temperature, top_k, 100 * repeats / N_SAMPLES,
                100 * broken / N_SAMPLES, example,
            ))
    return results


def print_sampling_settings():
    print(
        f"Samples per setting: {N_SAMPLES} | seeds 0..{N_SAMPLES - 1} | "
        f"cpu | max_new_tokens {MAX_NEW_TOKENS}"
    )
    print(f"Grid: temperatures {TEMPERATURES} | top_ks {TOP_KS}")
    print(f"Prompts: en_char {PROMPT!r} | ko_* <BOS> only")
    print("Stopping: en_char has no <EOS>; ko_* stop at <EOS> or token cap")
    print(
        f"Repeat: character n-gram {REPEAT_NGRAM}, "
        f"count >= {REPEAT_COUNT}; skip whitespace-only n-grams"
    )
    print("Broken: <UNK>, U+FFFD, or U+1100-U+11FF remaining after NFC")


def print_grid(name, results):
    print(f"\n{name}")
    print("T | k | repeat % | broken % | sample (seed 0)")
    for temperature, top_k, repeat_pct, broken_pct, text in results:
        example = text[:60].replace("\n", "\\n").replace("\r", "\\r")
        print(
            f"{temperature:.1f} | {top_k:2d} | {repeat_pct:8.1f} | "
            f"{broken_pct:8.1f} | {example}"
        )


def stopped_by_eos(ids, eos_id):
    return (
        eos_id is not None and bool(ids) and ids[-1] == eos_id
        and len(ids) < MAX_NEW_TOKENS
    )


def length_study(name, row, temperature, top_k):
    tokens = []
    chars = []
    eos_stops = cap_hits = 0
    for seed in range(N_SAMPLES):
        ids, text = draw_sample(row, temperature, top_k, seed)
        tokens.append(len(ids))
        chars.append(len(text))
        eos_stops += int(stopped_by_eos(ids, row["eos_id"]))
        cap_hits += int(len(ids) == MAX_NEW_TOKENS)
    chars_per_token = sum(chars) / sum(tokens)
    print(f"{name}: T={temperature:.1f} | k={top_k} | cap={MAX_NEW_TOKENS}")
    print(
        f"  generated tokens median/max: {statistics.median(tokens):g} / "
        f"{max(tokens)} | NFC characters min/median/max: {min(chars)} / "
        f"{statistics.median(chars):g} / {max(chars)}"
    )
    print(
        f"  characters/token: {chars_per_token:.3f} | "
        f"<EOS> stop: {100 * eos_stops / N_SAMPLES:.1f}% | "
        f"hit cap: {100 * cap_hits / N_SAMPLES:.1f}%"
    )
    if row["eos_id"] is None:
        print("  English has no <EOS>: always reaches the token cap.")


def print_defaults(grids):
    print(
        "\nDefaults chosen from samples and repeat/broken rates, "
        "not from BPC."
    )
    for language, defaults in DEFAULTS.items():
        name = defaults["model"]
        evidence = next(
            result for result in grids[name]
            if result[:2] == (defaults["temperature"], defaults["top_k"])
        )
        print(f"{language}: {defaults}")
        print(
            f"  grid evidence: {name} | T={evidence[0]:.1f} | "
            f"k={evidence[1]} | cap={MAX_NEW_TOKENS} | "
            f"repeat {evidence[2]:.1f}% | broken {evidence[3]:.1f}%"
        )


def main():
    set_seed(0)
    rows = load_rows()
    if rows is None:
        return
    print_sampling_settings()
    grids = {}
    for name, row in rows.items():
        print_candidates(name, row)
        grids[name] = sample_grid(name, row)
        print_grid(name, grids[name])
    print(
        f"\nLength study: {N_SAMPLES} samples | seeds 0..{N_SAMPLES - 1} | "
        f"max_new_tokens {MAX_NEW_TOKENS}"
    )
    print(
        "Generated token counts include terminal <EOS>; "
        "NFC text excludes it."
    )
    print("Characters/token = total NFC characters / total generated tokens.")
    print("<EOS> stop: last generated id is <EOS> and length < cap.")
    print("An <EOS> on the cap counts as hitting the cap.")
    for name, row in rows.items():
        for temperature, top_k in LENGTH_SETTINGS:
            length_study(name, row, temperature, top_k)
    print(
        "Compare lengths in NFC characters: "
        "syllable and jamo use different token units."
    )
    print_defaults(grids)


if __name__ == "__main__":
    main()
