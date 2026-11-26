import math
from pathlib import Path

import torch
from torch.nn import functional as F

from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.l03_bigram_counts import (
    OFFSET,
    count_pairs,
    mean_nll,
    smoothed_log_probs,
)
from s05_lm.l06_entropy import char_probs


def entropy(p):
    p = p[p > 0]
    return -(p * torch.log2(p)).sum().item()


def cross_entropy(p, q):
    return -(p * torch.log2(q)).sum().item()


def kl(p, q):
    return (p * torch.log2(p / q)).sum().item()


def check_coin():
    p = torch.tensor([0.5, 0.5], dtype=torch.float64)
    q = torch.tensor([0.9, 0.1], dtype=torch.float64)
    print("Coin (bits):")
    for symbol, cost in enumerate(-torch.log2(q)):
        print(f"  -log2 q[{symbol}]: {cost.item():.3f}")
    h_p = entropy(p)
    h_pq = cross_entropy(p, q)
    divergence = kl(p, q)
    total = h_p + divergence
    print(f"  H(p): {h_p:.3f}")
    print(f"  H(p, q): {h_pq:.3f}")
    print(f"  KL(p||q): {divergence:.3f}")
    print(f"  H(p) + KL(p||q): {total:.3f}")
    matches = torch.isclose(torch.tensor(h_pq), torch.tensor(total)).item()
    print(f"  H(p, q) equals H(p) + KL(p||q): {matches}")
    print(f"  KL(p||p): {kl(p, p):.3f}")


def nats_to_bits(loss):
    return loss / math.log(2)


def check_torch_loss():
    q = torch.tensor([0.9, 0.1], dtype=torch.float64)
    targets = torch.tensor([0, 1])
    logits = q.log().repeat(2, 1)
    loss = F.cross_entropy(logits, targets).item()
    print("\nPyTorch cross entropy:")
    print(f"  F.cross_entropy: {loss:.4f} nats")
    print(f"  Converted loss: {nats_to_bits(loss):.4f} bits")


def show_conversion():
    loss = 2.5
    bits = nats_to_bits(loss)
    size_bytes = bits * 1_000_000 / 8
    print("\nUnit conversion:")
    print(f"  {loss:.1f} nats: {bits:.4f} bits per character")
    print(f"  1,000,000 characters: {size_bytes:,.0f} bytes")
    print(f"  1,000,000 characters: {size_bytes / 1000:.1f} KB")


def compare_shakespeare():
    tok = load_tokenizers()["en_char"]
    V = len(tok) - OFFSET
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    val_text = Path("data/shakespeare_val.txt").read_text(encoding="utf-8")
    train_ids = torch.tensor(tok.encode(train_text))
    val_ids = torch.tensor(tok.encode(val_text))
    counts = count_pairs(train_ids - OFFSET, V)
    log_probs = smoothed_log_probs(counts, 1.0)
    print("\nTiny Shakespeare (bigram, alpha=1.0):")
    for name, ids in [("Train", train_ids), ("Val", val_ids)]:
        loss = mean_nll(log_probs, ids - OFFSET).item()
        bits = nats_to_bits(loss)
        print(
            f"  {name} mean NLL: {loss:.4f} nats, "
            f"{bits:.4f} bits per character"
        )
    val_bits = bits
    probs, _ = char_probs(train_text)
    baseline = entropy(probs)
    print(f"  Train unigram entropy: {baseline:.4f} bits per character")
    print(f"  Bigram val: {val_bits:.4f} bits per character")
    print(f"  Bits saved per character: {baseline - val_bits:.4f}")


def main():
    check_coin()
    check_torch_loss()
    show_conversion()
    compare_shakespeare()


if __name__ == "__main__":
    main()
