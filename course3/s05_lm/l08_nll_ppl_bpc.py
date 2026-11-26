import csv
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.normalize import normalize
from s05_lm.l03_bigram_counts import (
    OFFSET,
    count_pairs,
    smoothed_log_probs,
)


ALPHA = 0.1


def nll_per_token(logits, targets):
    return F.cross_entropy(logits, targets, reduction="none")


def token_metrics(nll):
    mean_nll = nll.mean().item()
    perplexity = math.exp(mean_nll)
    bits_per_token = mean_nll / math.log(2)
    return mean_nll, perplexity, bits_per_token


def check_uniform():
    tok = load_tokenizers()["ko_syllable"]
    V = len(tok)
    N = 8
    logits = torch.zeros(N, V)
    torch.manual_seed(0)
    targets = torch.randint(V, (N,))
    nll = nll_per_token(logits, targets)
    mean_nll, perplexity, bits_per_token = token_metrics(nll)
    print("Uniform model (ko_syllable):")
    print(f"  V: {V}")
    print(f"  Mean NLL: {mean_nll:.4f} nats")
    print(f"  ln V: {math.log(V):.4f}")
    print(f"  Perplexity: {perplexity:.2f}")
    print(f"  Bits per token: {bits_per_token:.4f}")
    print(f"  log2 V: {math.log2(V):.4f}")


def check_bigram():
    tok = load_tokenizers()["en_char"]
    V = len(tok) - OFFSET
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    val_text = Path("data/shakespeare_val.txt").read_text(encoding="utf-8")
    train_ids = torch.tensor(tok.encode(train_text)) - OFFSET
    val_ids = torch.tensor(tok.encode(val_text)) - OFFSET
    counts = count_pairs(train_ids, V)
    log_probs = smoothed_log_probs(counts, 1.0)
    logits = log_probs[val_ids[:-1]]
    targets = val_ids[1:]
    nll = nll_per_token(logits, targets)
    mean_nll, perplexity, bits_per_token = token_metrics(nll)
    matches = math.isclose(2 ** bits_per_token, perplexity)
    print("\nTiny Shakespeare val (bigram, alpha=1.0):")
    print(f"  Scored tokens: {nll.numel()}")
    print(f"  Mean NLL: {mean_nll:.4f} nats")
    print(f"  Perplexity: {perplexity:.4f}")
    print(f"  Bits per token: {bits_per_token:.4f}")
    print(f"  2 ** bits per token equals perplexity: {matches}")


def bpc(nll_sum_nats, n_chars):
    return nll_sum_nats / math.log(2) / n_chars


def review_texts(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return [normalize(row[1]) for row in rows]


def stream_ids(tok, texts):
    ids = []
    for text in texts:
        ids.extend([tok.bos_id, *tok.encode(text), tok.eos_id])
    return torch.tensor(ids, dtype=torch.int64)


def bigram_log_probs(tok, texts):
    V = len(tok)
    ids = stream_ids(tok, texts)
    prev, cur = ids[:-1], ids[1:]
    counts = torch.bincount(prev * V + cur, minlength=V * V)
    return smoothed_log_probs(counts.reshape(V, V), ALPHA)


def split_reviews(tokenizers, texts):
    common, set_aside = [], []
    for text in texts:
        has_unk = any(
            tok.unk_id in tok.encode(text) for tok in tokenizers.values()
        )
        if has_unk:
            set_aside.append(text)
        else:
            common.append(text)
    return common, set_aside


def score_reviews(tok, log_probs, texts):
    losses = []
    n_chars = 0
    for text in texts:
        ids = torch.tensor([tok.bos_id, *tok.encode(text), tok.eos_id])
        losses.append(-log_probs[ids[:-1], ids[1:]])
        n_chars += len(normalize(text)) + 1
    return torch.cat(losses).double(), n_chars


def print_token_row(name, tok, nll, n_chars):
    mean_nll, perplexity, bits_per_token = token_metrics(nll)
    value = bpc(nll.sum().item(), n_chars)
    print(
        f"{name:<12} {len(tok):>5} {nll.numel():>8} {n_chars:>8} "
        f"{mean_nll:>9.4f} {perplexity:>8.2f} "
        f"{bits_per_token:>10.4f} {value:>8.4f}"
    )


def compare_tokenizers():
    loaded = load_tokenizers()
    tokenizers = {name: loaded[name] for name in ("ko_syllable", "ko_jamo")}
    train = review_texts("data/nsmc_train.tsv")
    val = review_texts("data/nsmc_val.tsv")
    common, set_aside = split_reviews(tokenizers, val)
    print(f"\nNSMC val (count bigram, alpha={ALPHA}):")
    print(f"  Common reviews: {len(common)}")
    print(
        f"  Set-aside reviews (UNK under either tokenizer): {len(set_aside)}"
    )
    print(
        f"{'Tokenizer':<12} {'V':>5} {'Tokens':>8} {'Chars':>8} "
        f"{'NLL/token':>9} {'PPL/token':>8} {'Bits/token':>10} {'BPC':>8}"
    )
    totals = {}
    replaced = {}
    for name, tok in tokenizers.items():
        log_probs = bigram_log_probs(tok, train)
        nll, n_chars = score_reviews(tok, log_probs, common)
        print_token_row(name, tok, nll, n_chars)
        totals[name] = (nll.numel(), n_chars)
        nll, n_chars = score_reviews(tok, log_probs, set_aside)
        replaced[name] = bpc(nll.sum().item(), n_chars)
    syllable_tokens, syllable_chars = totals["ko_syllable"]
    jamo_tokens, jamo_chars = totals["ko_jamo"]
    ratio = jamo_tokens / syllable_tokens
    print(f"  Jamo / syllable token ratio: {ratio:.2f}")
    print(f"  Same character denominator: {syllable_chars == jamo_chars}")
    print("  Set-aside reviews: UNK-replaced (not comparable)")
    for name, value in replaced.items():
        print(f"    {name}: BPC {value:.4f}")


def main():
    check_uniform()
    check_bigram()
    compare_tokenizers()


if __name__ == "__main__":
    main()
