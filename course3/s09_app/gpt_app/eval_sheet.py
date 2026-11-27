import gc
import statistics
import time
import unicodedata
from collections import Counter

import torch

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.bigram import BigramModel, train_bigram
from s05_lm.lm_harness.lm_tools import evaluate_bpc, generate
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import load_tokenizer
from s08_speed.l06_kv_cache import BEST_PATH, PROMPT, load_model
from s08_speed.speed_lab.bench_train import read_memory, sync
from s09_app.gpt_app.compare_tokenizers import common_reviews, load_best
from s09_app.gpt_app.ko_data import build_stream, load_reviews


N_SAMPLES = 50
TEMPERATURE = 0.8
TOP_K = 20
MAX_NEW_TOKENS = 200
REPEAT_NGRAM = 5
REPEAT_COUNT = 3
SPEED_TOKENS = 200
WARMUP = 1
REPEATS = 3
MEMORY_CHUNK = 10


def load_models():
    if not BEST_PATH.exists():
        print(
            "Missing checkpoint. Train first: uv run python -m "
            "s07_gpt.mini_gpt.train"
        )
        return None
    model, _ = load_model()
    ckpt = torch.load(BEST_PATH, map_location="cpu")
    print(f"en_char: checkpoint step {ckpt['step']}")
    del ckpt
    loaded = {}
    for name in ("ko_syllable", "ko_jamo"):
        result = load_best(name)
        if result is None:
            tokenizer = name.removeprefix("ko_")
            print(
                "Missing checkpoint. Train first: uv run python -m "
                f"s09_app.gpt_app.train_ko --tokenizer {tokenizer}"
            )
            return None
        loaded[name] = result[:2]
    tokenizers = {name: tok for name, (_, tok) in loaded.items()}
    reviews = common_reviews(load_reviews("val"), tokenizers)
    if not reviews:
        print("No common validation reviews.")
        return None
    _, stream, n_chars = load_stream("en_char", "val")
    rows = {
        "en_char": {
            "model": model, "tok": load_tokenizer(), "val": stream,
            "n_chars": n_chars, "bos_id": None, "unit": "en_char",
        },
    }
    print("en_char: shakespeare val")
    n_chars = sum(len(review) + 1 for review in reviews)
    for name, (model, tok) in loaded.items():
        rows[name] = {
            "model": model, "tok": tok,
            "val": torch.tensor(build_stream(reviews, tok)),
            "n_chars": n_chars, "bos_id": tok.bos_id, "unit": name,
        }
        print(f"{name}: common val reviews kept {len(reviews)}")
    return rows


def bpc_row(row, device):
    model = row["model"].to(device)
    block_size = model.config.block_size
    model_bpc = evaluate_bpc(
        model, row["val"].to(device), block_size, row["n_chars"],
        bos_id=row["bos_id"],
    )
    model.cpu()
    tok, train, _ = load_stream(row["unit"], "train")
    bigram = BigramModel(train_bigram(train, len(tok)))
    bigram_bpc = evaluate_bpc(
        bigram, row["val"], block_size, row["n_chars"],
        bos_id=row["bos_id"],
    )
    return {
        "model_bpc": model_bpc, "bigram_bpc": bigram_bpc,
        "passed": model_bpc < bigram_bpc,
    }


def prompt_ids(row):
    ids = (
        row["tok"].encode(PROMPT) if row["bos_id"] is None
        else [row["bos_id"]]
    )
    return torch.tensor([ids], dtype=torch.long)


def is_repeated(text):
    counts = Counter(
        text[i:i + REPEAT_NGRAM]
        for i in range(len(text) - REPEAT_NGRAM + 1)
        if not text[i:i + REPEAT_NGRAM].isspace()
    )
    return any(count >= REPEAT_COUNT for count in counts.values())


def is_broken(text):
    text = unicodedata.normalize("NFC", text)
    if "<UNK>" in text or "\ufffd" in text:
        return True
    return any("\u1100" <= char <= "\u11ff" for char in text)


def sample_row(name, row):
    model = row["model"].cpu()
    tok = row["tok"]
    prompt = prompt_ids(row)
    eos_id = None if row["bos_id"] is None else tok.eos_id
    counts = {"repeat": 0, "broken": 0}
    examples = {"repeat": None, "broken": None}
    for i in range(N_SAMPLES):
        generator = torch.Generator().manual_seed(i)
        ids = generate(
            model, prompt, MAX_NEW_TOKENS, model.config.block_size,
            temperature=TEMPERATURE, top_k=TOP_K, eos_id=eos_id,
            generator=generator,
        )[0, prompt.size(1):].tolist()
        if ids and ids[-1] == eos_id:
            ids = ids[:-1]
        text = unicodedata.normalize("NFC", tok.decode(ids))
        flags = {"repeat": is_repeated(text), "broken": is_broken(text)}
        for rule, flagged in flags.items():
            counts[rule] += int(flagged)
            if flagged and examples[rule] is None:
                examples[rule] = text[:80].replace("\n", "\\n")
                examples[rule] = examples[rule].replace("\r", "\\r")
    for rule, example in examples.items():
        print(f"{name}: {rule} example: {example or 'none'}")
    return {
        "repeat_pct": 100 * counts["repeat"] / N_SAMPLES,
        "broken_pct": 100 * counts["broken"] / N_SAMPLES,
        "samples": N_SAMPLES,
    }


def print_sampling_settings():
    print(
        f"Samples: {N_SAMPLES} | seeds 0..{N_SAMPLES - 1} | cpu | "
        f"temperature {TEMPERATURE} | top_k {TOP_K} | "
        f"max_new_tokens {MAX_NEW_TOKENS}"
    )
    print(f"Prompts: en_char {PROMPT!r} | ko_* <BOS> only; stop at <EOS>")
    print(
        f"Repeat: character n-gram {REPEAT_NGRAM}, "
        f"count >= {REPEAT_COUNT}; skip whitespace-only n-grams"
    )
    print("Broken: <UNK>, U+FFFD, or U+1100-U+11FF remaining after NFC")


def measure_speed(model, prompt_ids, device):
    model.to(device).eval()
    prompt = prompt_ids.to(device)
    block_size = model.config.block_size
    if prompt.size(1) + SPEED_TOKENS > block_size:
        raise ValueError("Speed prompt and tokens must fit block_size.")

    def run(sample_memory=False):
        idx = prompt
        sampled_peak = 0
        chunk = MEMORY_CHUNK if device.type == "mps" else SPEED_TOKENS
        for start in range(0, SPEED_TOKENS, chunk):
            idx = generate(
                model, idx, min(chunk, SPEED_TOKENS - start), block_size,
                temperature=TEMPERATURE, top_k=TOP_K, eos_id=None,
                generator=None,
            )
            if sample_memory and device.type == "mps":
                sampled_peak = max(sampled_peak, read_memory(device))
        return sampled_peak

    for i in range(WARMUP):
        torch.manual_seed(i)
        run()
    sync(device)
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    elif device.type == "mps":
        torch.mps.empty_cache()
    seconds = []
    sampled_peak = 0
    for i in range(REPEATS):
        torch.manual_seed(i)
        sync(device)
        started_at = time.perf_counter()
        memory = run(sample_memory=True)
        sync(device)
        seconds.append(time.perf_counter() - started_at)
        sampled_peak = max(sampled_peak, memory)
    memory = sampled_peak if device.type == "mps" else read_memory(device)
    return {
        "tokens_per_sec": SPEED_TOKENS / statistics.median(seconds),
        "memory_mb": None if memory is None else memory / 1_000_000,
    }


def print_table(rows):
    print(
        f"{'model':<12} | {'val BPC':>7} | {'bigram BPC':>10} | {'pass':>4}"
        f" | {'repeat %':>8} | {'broken %':>8} | {'samples':>7}"
        f" | {'tokens/s':>8} | {'memory MB':>9}"
    )
    for name, row in rows.items():
        passed = "yes" if row["passed"] else "no"
        memory = row["memory_mb"]
        memory_text = "n/a" if memory is None else f"{memory:.2f}"
        print(
            f"{name:<12} | {row['model_bpc']:>7.4f} | "
            f"{row['bigram_bpc']:>10.4f} | {passed:>4} | "
            f"{row['repeat_pct']:>8.1f} | {row['broken_pct']:>8.1f} | "
            f"{row['samples']:>7} | {row['tokens_per_sec']:>8.2f} | "
            f"{memory_text:>9}"
        )


def main():
    set_seed(0)
    rows = load_models()
    if rows is None:
        return
    device = get_device()
    for row in rows.values():
        row.update(bpc_row(row, device))
    print_sampling_settings()
    for name, row in rows.items():
        row.update(sample_row(name, row))
    print(
        f"Speed: {SPEED_TOKENS} new tokens | warmup {WARMUP} | "
        f"repeats {REPEATS} | median seconds | eos_id=None | "
        f"temperature {TEMPERATURE} | top_k {TOP_K}"
    )
    for row in rows.values():
        row.update(measure_speed(row["model"], prompt_ids(row), device))
        row["model"].cpu()
    print_table(rows)
    memory_method = {
        "cuda": "peak allocated",
        "mps": "sampled peak of current allocation, not a true peak",
        "cpu": "not measured",
    }[device.type]
    print(f"{device}: {memory_method}; speed and memory on this machine")


if __name__ == "__main__":
    main()
