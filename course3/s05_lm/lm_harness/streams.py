import csv
from pathlib import Path

import torch

from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.normalize import normalize


def _read_reviews(path):
    with Path(path).open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return [normalize(row[1]) for row in rows]


def load_stream(unit, split):
    tok = load_tokenizers()[unit]
    if unit == "en_char":
        text = normalize(
            Path(f"data/shakespeare_{split}.txt").read_text(encoding="utf-8")
        )
        stream = torch.tensor(tok.encode(text), dtype=torch.int64)
        n_chars = len(text) - 1
    else:
        texts = _read_reviews(f"data/nsmc_{split}.tsv")
        ids = []
        for text in texts:
            ids.extend([tok.bos_id, *tok.encode(text), tok.eos_id])
        stream = torch.tensor(ids, dtype=torch.int64)
        n_chars = sum(len(text) + 1 for text in texts)
    return tok, stream, n_chars
