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


def main():
    tok = load_tokenizers()["en_char"]
    chars = tok.vocab[OFFSET:]
    V = len(tok) - OFFSET
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    train_ids = torch.tensor(tok.encode(train_text)) - OFFSET
    assert (train_ids >= 0).all() and (train_ids < V).all()
    counts = count_pairs(train_ids, V)
    show_counts(counts, train_ids, chars)


if __name__ == "__main__":
    main()
