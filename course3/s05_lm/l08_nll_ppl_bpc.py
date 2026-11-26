import math
from pathlib import Path

import torch
from torch.nn import functional as F

from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.l03_bigram_counts import (
    OFFSET,
    count_pairs,
    smoothed_log_probs,
)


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


def main():
    check_uniform()
    check_bigram()


if __name__ == "__main__":
    main()
