import math
from collections import Counter

import torch

from s03_tokenizers.workbench.build import (
    load_nsmc_train_text,
    load_shakespeare_train_text,
)


def entropy_bits(p):
    p = p[p > 0]
    return (-(p * torch.log2(p)).sum()).item()


def info_bits(p):
    return math.log2(1 / p)


def check_known():
    print("Known entropies (bits):")
    cases = [
        ("Fair coin", [0.5, 0.5]),
        ("Biased coin", [0.9, 0.1]),
        ("Fair die", [1 / 6] * 6),
        ("Uniform over 65", [1 / 65] * 65),
        ("Coin with a zero entry", [0.5, 0.5, 0.0]),
    ]
    for name, values in cases:
        p = torch.tensor(values, dtype=torch.float64)
        print(f"  {name}: {entropy_bits(p):.3f}")
    print(f"  log2(65): {math.log2(65):.3f}")

    print("\nSingle-event information content:")
    for label, p in [("1/2", 1 / 2), ("1/8", 1 / 8), ("1", 1)]:
        print(f"  p = {label}: {info_bits(p):.3f} bits")


def char_probs(text):
    entries = Counter(text).most_common()
    chars = [char for char, count in entries]
    counts = [count for char, count in entries]
    counts = torch.tensor(counts, dtype=torch.float64)
    return counts / counts.sum(), chars


def report(name, text):
    probs, chars = char_probs(text)
    V = len(chars)
    print(f"\n{name} (train):")
    print(f"  Characters: {len(text):,}")
    print(f"  Distinct characters V: {V:,}")
    print(f"  Unigram entropy: {entropy_bits(probs):.4f} bits")
    print(f"  Uniform maximum log2(V): {math.log2(V):.4f} bits")
    groups = [
        ("5 most frequent characters", range(5)),
        ("3 rarest characters", range(V - 1, V - 4, -1)),
    ]
    for label, indices in groups:
        print(f"  {label}:")
        for i in indices:
            p = probs[i].item()
            print(
                f"    {chars[i]!r}: p = {p:.8f}, "
                f"-log2 p = {info_bits(p):.4f} bits"
            )


def main():
    check_known()
    report("Tiny Shakespeare", load_shakespeare_train_text())
    report("NSMC", load_nsmc_train_text())


if __name__ == "__main__":
    main()
