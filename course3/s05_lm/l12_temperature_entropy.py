import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F

from common.plotting import save_figure
from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.l03_bigram_counts import OFFSET, count_pairs, smoothed_log_probs
from s05_lm.l06_entropy import entropy_bits


def temperature_probs(logits, T):
    return F.softmax(logits / T, dim=-1)


def tail_mass(probs, k):
    sorted_probs = probs.sort(descending=True).values
    return sorted_probs[k:].sum().item()


def top_k_probs(probs, k):
    values, indices = probs.topk(k)
    kept = torch.zeros_like(probs)
    kept[indices] = values
    return kept / kept.sum()


def check_known(logits):
    print("Three logits: [2.0, 1.0, 0.0]")
    print(f"{'T':>8} {'Probabilities':>22} {'Entropy (bits)':>16}")
    for T in [0.5, 1.0, 2.0]:
        probs = temperature_probs(logits, T)
        values = ", ".join(f"{p:.2f}" for p in probs.tolist())
        print(f"{T:8.2f} {values:>22} {entropy_bits(probs):16.4f}")
    print(f"Uniform upper bound log2(3): {math.log2(3):.4f} bits")

    print("\nNear the temperature limits:")
    for T in [0.05, 100.0]:
        probs = temperature_probs(logits, T)
        values = ", ".join(f"{p:.2f}" for p in probs.tolist())
        print(f"{T:8.2f} {values:>22} {entropy_bits(probs):16.4f}")


def show_distribution(logits, chars):
    V = len(chars)
    probs = temperature_probs(logits, 1.0)
    print(f"\nVocabulary size V: {V}")
    print(f"Context character: {' '!r}")
    print("Top 5 next characters at T = 1.0:")
    values, indices = probs.topk(5)
    for value, index in zip(values.tolist(), indices.tolist()):
        print(f"  {chars[index]!r}: {value:.4f}")

    print("\nSpace-context entropy:")
    print(f"{'T':>8} {'Entropy (bits)':>16} {'Largest probability':>22}")
    for T in [0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 4.0]:
        tempered = temperature_probs(logits, T)
        print(
            f"{T:8.2f} {entropy_bits(tempered):16.4f} "
            f"{tempered.max().item():22.4f}"
        )
    print(f"Uniform upper bound log2(V): {math.log2(V):.4f} bits")

    cold_probs = temperature_probs(logits, 0.5)
    hot_probs = temperature_probs(logits, 2.0)
    print("\nTail mass before top-k filtering:")
    print("Expected tail draws: 200 draws from the same space context")
    print(
        f"{'k':>4} {'Tail T=1.0':>12} {'200 * tail T=1.0':>18} "
        f"{'Tail T=0.5':>12} {'Tail T=2.0':>12}"
    )
    for k in [1, 3, 5, 10, 20, 40]:
        tail = tail_mass(probs, k)
        print(
            f"{k:4d} {tail:12.4f} {200 * tail:18.1f} "
            f"{tail_mass(cold_probs, k):12.4f} "
            f"{tail_mass(hot_probs, k):12.4f}"
        )

    k = 10
    filtered = top_k_probs(probs, k)
    scale = 1 / (1 - tail_mass(probs, k))
    print(f"\nTop-k normalization at T = 1.0, k = {k}:")
    print(f"Probability sum after top-k: {filtered.sum().item():.6f}")
    print(f"Kept-entry scale factor 1 / (1 - tail): {scale:.6f}")
    print(f"Top-1 probability before: {probs.max().item():.6f}")
    print(f"Top-1 probability after: {filtered.max().item():.6f}")
    print(f"Top-1 before * scale: {probs.max().item() * scale:.6f}")


def plot_distributions(example_logits, space_logits):
    temperatures = torch.linspace(0.05, 5.0, 100).tolist()
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for logits, label, color in [
        (example_logits, "Three logits", "tab:blue"),
        (space_logits, "Space context", "tab:orange"),
    ]:
        entropies = [
            entropy_bits(temperature_probs(logits, T))
            for T in temperatures
        ]
        axes[0].plot(temperatures, entropies, label=label, color=color)
        axes[0].axhline(
            math.log2(len(logits)),
            linestyle="--",
            color=color,
            label=f"{label} upper bound",
        )
    axes[0].set_xlabel("Temperature T")
    axes[0].set_ylabel("Entropy (bits)")
    axes[0].set_title("Temperature and entropy")
    axes[0].legend()

    ks = range(1, len(space_logits) + 1)
    for T in [0.5, 1.0, 2.0]:
        probs = temperature_probs(space_logits, T)
        tails = [tail_mass(probs, k) for k in ks]
        axes[1].plot(ks, tails, label=f"T = {T:g}")
    axes[1].set_xlabel("Top-k size k")
    axes[1].set_ylabel("Tail probability mass")
    axes[1].set_title("Space context: probability removed by top-k")
    axes[1].legend()
    fig.tight_layout()
    path = save_figure(fig, "outputs/s05_lm/l12_temperature_entropy.png")
    print(f"\nSaved figure: {path}")


def main():
    example_logits = torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64)
    check_known(example_logits)

    tok = load_tokenizers()["en_char"]
    chars = tok.vocab[OFFSET:]
    V = len(tok) - OFFSET
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    train_ids = torch.tensor(tok.encode(train_text)) - OFFSET
    counts = count_pairs(train_ids, V)
    log_probs = smoothed_log_probs(counts.double(), 1.0)
    logits = log_probs[chars.index(" ")]
    show_distribution(logits, chars)
    plot_distributions(example_logits, logits)


if __name__ == "__main__":
    main()
