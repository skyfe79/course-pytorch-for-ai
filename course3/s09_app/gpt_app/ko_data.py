import csv
from pathlib import Path

import torch

from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.normalize import normalize
from s05_lm.lm_harness.streams import load_stream


def load_reviews(split):
    path = Path(f"data/nsmc_{split}.tsv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return [normalize(row[1]) for row in rows]


def build_stream(reviews, tok) -> list[int]:
    ids = []
    for review in reviews:
        ids.extend([tok.bos_id, *tok.encode(review), tok.eos_id])
    return ids


def make_streams(tok):
    train_ids = build_stream(load_reviews("train"), tok)
    val_ids = build_stream(load_reviews("val"), tok)
    return (
        torch.tensor(train_ids, dtype=torch.int64),
        torch.tensor(val_ids, dtype=torch.int64),
    )


def load_syllable_streams():
    tok = load_tokenizers()["ko_syllable"]
    train_ids, val_ids = make_streams(tok)
    return train_ids, val_ids, len(tok)


def load_jamo_streams():
    tok = load_tokenizers()["ko_jamo"]
    train_ids, val_ids = make_streams(tok)
    return train_ids, val_ids, len(tok)


def count_unk(ids, tok):
    return int((ids == tok.unk_id).sum().item())


def print_streams(name, train_ids, val_ids, vocab_size, tok):
    print()
    print(f"{name} streams")
    print(f"vocab size: {vocab_size:,}")
    print(f"train stream length: {len(train_ids):,}")
    print(f"val stream length: {len(val_ids):,}")
    print(f"train UNK: {count_unk(train_ids, tok):,}")
    print(f"val UNK: {count_unk(val_ids, tok):,}")


def main():
    tokenizers = load_tokenizers()
    tok = tokenizers["ko_syllable"]
    reviews = load_reviews("train")[:3]
    ids = build_stream(reviews, tok)
    print(f"reviews: {len(reviews)} | stream length: {len(ids)}")
    print(ids[:20])
    bos_positions = [i for i, token in enumerate(ids) if token == tok.bos_id]
    eos_positions = [i for i, token in enumerate(ids) if token == tok.eos_id]
    print(f"BOS at: {bos_positions}")
    print(f"EOS at: {eos_positions}")
    print(tok.decode(ids[bos_positions[0]:eos_positions[0] + 1]))

    train_ids, val_ids = make_streams(tok)
    print_streams("syllable", train_ids, val_ids, len(tok), tok)
    assert torch.equal(train_ids, load_stream("ko_syllable", "train")[1])
    print("same as s05 stream: True")

    jamo_tok = tokenizers["ko_jamo"]
    jamo_train_ids, jamo_val_ids = make_streams(jamo_tok)
    print_streams(
        "jamo", jamo_train_ids, jamo_val_ids, len(jamo_tok), jamo_tok
    )

    print()
    print("jamo / syllable")
    print(f"train: {len(jamo_train_ids) / len(train_ids):.2f}")
    print(f"val: {len(jamo_val_ids) / len(val_ids):.2f}")
    print(f"vocab syllable / jamo: {len(tok) / len(jamo_tok):.1f}")


if __name__ == "__main__":
    main()
