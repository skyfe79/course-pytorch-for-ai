import csv
from pathlib import Path

import torch

from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.normalize import normalize


def get_batch(stream, batch_size, block_size, generator):
    starts = torch.randint(
        0, len(stream) - block_size, (batch_size,), generator=generator
    )
    x = torch.stack([stream[s:s + block_size] for s in starts])
    y = torch.stack([stream[s + 1:s + block_size + 1] for s in starts])
    return x, y


def check_small_stream():
    stream = torch.arange(20)
    batch_size = 4
    block_size = 8
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(stream, batch_size, block_size, generator)
    print("Small stream:")
    print(f"  Stream: {stream.tolist()}")
    print(f"  x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
    for r in range(batch_size):
        print(f"  Row {r}: x = {x[r].tolist()}, y = {y[r].tolist()}")
    shifted = torch.equal(x[:, 1:], y[:, :-1])
    print(f"  y is x shifted one position left: {shifted}")
    largest_start = len(stream) - block_size - 1
    print(f"  Largest possible start: {largest_start}")
    print(f"  Last y token index at that start: {largest_start + block_size}")
    print(f"  randint upper bound (exclusive): {len(stream) - block_size}")


def wrap_review(tok, text):
    return [tok.bos_id, *tok.encode(text), tok.eos_id]


def review_texts(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return [normalize(row[1]) for row in rows]


def build_stream(tok, texts):
    ids = []
    for text in texts:
        ids.extend(wrap_review(tok, text))
    return torch.tensor(ids, dtype=torch.int64)


def check_review_stream():
    tok = load_tokenizers()["ko_syllable"]
    texts = review_texts("data/nsmc_train.tsv")
    stream = build_stream(tok, texts)
    print("\nNSMC review stream:")
    print(f"  Reviews: {len(texts)}")
    print(f"  Stream length: {len(stream)}")
    print(f"  BOS count: {(stream == tok.bos_id).sum().item()}")
    print(f"  EOS count: {(stream == tok.eos_id).sum().item()}")
    print("  First three wrapped reviews:")
    for text in texts[:3]:
        print(f"    {tok.decode(wrap_review(tok, text))}")
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(stream, 8, 32, generator)
    print(f"  x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
    boundaries = (x[:, :-1] == tok.eos_id) & (x[:, 1:] == tok.bos_id)
    r, eos_index = boundaries.nonzero()[0].tolist()
    print(f"  First row crossing a review boundary (row {r}):")
    print(f"    {tok.decode(x[r].tolist())}")
    print("  Through EOS (end of the previous review):")
    print(f"    {tok.decode(x[r, :eos_index + 1].tolist())}")
    print("  From BOS (start of the next review):")
    print(f"    {tok.decode(x[r, eos_index + 1:].tolist())}")
    crossing_rows = boundaries.any(dim=1).sum().item()
    print(f"  Rows crossing at least one review boundary: {crossing_rows}/8")
    shifted = torch.equal(x[r, 1:], y[r, :-1])
    print(f"  Row {r}: y is x shifted one position left: {shifted}")


def main():
    check_small_stream()
    check_review_stream()


if __name__ == "__main__":
    main()
