import math
from pathlib import Path

import torch

from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.char_tokenizer import SPECIALS


OFFSET = len(SPECIALS)


def count_pairs(ids, V):
    counts = torch.zeros(V, V, dtype=torch.int64)
    ids = ids.tolist()
    for prev, cur in zip(ids[:-1], ids[1:]):
        counts[prev, cur] += 1
    return counts


def show_counts(counts, train_ids, chars):
    V = len(chars)
    total = counts.sum().item()
    expected = len(train_ids) - 1
    nonzero = (counts > 0).sum().item()
    print(f"Count table shape: {tuple(counts.shape)}")
    print(f"Total counted pairs: {total}")
    print(f"len(train ids) - 1: {expected}")
    print(f"Counted pairs equal len(train ids) - 1: {total == expected}")
    print(f"Possible pairs: {V * V}")
    print(f"Non-zero cells: {nonzero}")
    print(f"Zero cells: {V * V - nonzero}")
    print("Top 5 pairs:")
    values, indices = counts.flatten().topk(5)
    for value, index in zip(values.tolist(), indices.tolist()):
        prev, cur = divmod(index, V)
        print(f"  {chars[prev]!r} -> {chars[cur]!r}: {value}")

    row = counts[chars.index("q")]
    print("Non-zero counts after 'q':")
    for cur in row.nonzero().flatten().tolist():
        print(f"  'q' -> {chars[cur]!r}: {row[cur].item()}")


def to_probs(counts):
    return counts / counts.sum(dim=1, keepdim=True)


def mean_nll(log_probs, ids):
    return -log_probs[ids[:-1], ids[1:]].mean()


def show_probs(counts, train_ids, val_ids, chars):
    V = len(chars)
    print("\nRow normalization:")
    print(
        "Row-sum shape with keepdim=True: "
        f"{tuple(counts.sum(dim=1, keepdim=True).shape)}"
    )
    print(f"Row-sum shape without keepdim: {tuple(counts.sum(dim=1).shape)}")
    probs = to_probs(counts)
    row_sums = probs.sum(dim=1)
    matches = torch.allclose(row_sums, torch.ones(V))
    deviation = (row_sums - 1).abs().max().item()
    print(f"Every probability row sums to 1: {matches}")
    print(f"Max absolute row-sum deviation: {deviation:.2e}")
    row = probs[chars.index("q")]
    print("Non-zero probabilities after 'q':")
    for cur in row.nonzero().flatten().tolist():
        print(f"  'q' -> {chars[cur]!r}: {row[cur].item():.4f}")

    log_probs = probs.log()
    inf_cells = torch.isinf(log_probs).sum().item()
    zero_cells = (counts == 0).sum().item()
    print(f"-inf log-prob cells: {inf_cells}")
    print(f"-inf cells equal zero-count cells: {inf_cells == zero_cells}")
    train_loss = mean_nll(log_probs, train_ids).item()
    val_loss = mean_nll(log_probs, val_ids).item()
    print(f"Train mean NLL without smoothing: {train_loss:.4f}")
    print(f"Val mean NLL without smoothing: {val_loss:.4f}")
    unseen = counts[val_ids[:-1], val_ids[1:]] == 0
    print(f"Validation pairs unseen in train: {unseen.sum().item()}")
    first = unseen.nonzero()[0].item()
    prev, cur = val_ids[first:first + 2].tolist()
    print(f"First unseen validation pair: {chars[prev]!r} -> {chars[cur]!r}")


def smoothed_log_probs(counts, alpha):
    smoothed = counts + alpha
    probs = smoothed / smoothed.sum(dim=1, keepdim=True)
    return probs.log()


def show_smoothing(counts, train_ids, val_ids):
    print("\nAdd-alpha smoothing:")
    print(f"{'alpha':>8} {'train NLL':>12} {'val NLL':>12}")
    results = []
    for alpha in [0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]:
        log_probs = smoothed_log_probs(counts, alpha)
        train_loss = mean_nll(log_probs, train_ids).item()
        val_loss = mean_nll(log_probs, val_ids).item()
        print(f"{alpha:8.2f} {train_loss:12.4f} {val_loss:12.4f}")
        results.append((alpha, val_loss))

    V = counts.shape[0]
    print(f"Uniform-model NLL (ln V = ln {V}): {math.log(V):.4f}")
    probs = smoothed_log_probs(counts, 1.0).exp()
    matches = torch.allclose(probs.sum(dim=1), torch.ones(V))
    print(f"Smoothed rows sum to 1 (alpha=1.0): {matches}")
    print(f"Minimum probability (alpha=1.0): {probs.min().item():.2e}")
    best_alpha, best_loss = min(results, key=lambda result: result[1])
    print(f"Best alpha on val: {best_alpha}, val NLL: {best_loss:.4f}")


def main():
    tok = load_tokenizers()["en_char"]
    chars = tok.vocab[OFFSET:]
    V = len(tok) - OFFSET
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    val_text = Path("data/shakespeare_val.txt").read_text(encoding="utf-8")
    train_ids = torch.tensor(tok.encode(train_text)) - OFFSET
    val_ids = torch.tensor(tok.encode(val_text)) - OFFSET
    assert (train_ids >= 0).all() and (train_ids < V).all()
    assert (val_ids >= 0).all() and (val_ids < V).all()
    counts = count_pairs(train_ids, V)
    show_counts(counts, train_ids, chars)
    show_probs(counts, train_ids, val_ids, chars)
    show_smoothing(counts, train_ids, val_ids)


if __name__ == "__main__":
    main()
