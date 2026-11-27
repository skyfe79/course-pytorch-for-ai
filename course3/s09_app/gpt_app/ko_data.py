import csv
from pathlib import Path

from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.normalize import normalize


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


if __name__ == "__main__":
    main()
