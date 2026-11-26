import csv
from pathlib import Path

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers


def load_reviews(n=8):
    samples = []
    path = Path("data/nsmc_train.tsv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        for _, document, label in rows:
            if not document.strip():
                continue
            samples.append((document, int(label)))
            if len(samples) == n:
                break
    return samples


class MeanPool(nn.Module):
    def __init__(self, vocab_size, d, pad_id):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.pad_id = pad_id

    def forward(self, ids):
        mask = ids != self.pad_id
        e = self.emb(ids) * mask[..., None]
        count = mask.sum(1, keepdim=True).clamp(min=1)
        return e.sum(1) / count


def main():
    set_seed(0)
    torch.set_printoptions(precision=4)
    tok = load_tokenizers()["ko_syllable"]
    rows = load_reviews()
    sequences = [
        torch.tensor(tok.encode(text), dtype=torch.long)
        for text, _ in rows
    ]
    ids = pad_sequence(
        sequences, batch_first=True, padding_value=tok.pad_id
    )
    y = torch.tensor([label for _, label in rows], dtype=torch.long)
    d = 8
    pool = MeanPool(len(tok), d, tok.pad_id)
    mask = ids != tok.pad_id
    vectors = pool(ids)
    print(f"Vocabulary size: {len(tok)}")
    print(f"IDs shape: {ids.shape}")
    print(f"Real token counts: {mask.sum(1)}")
    print(f"Sentence vectors shape: {vectors.shape}")
    unpadded_mean = pool.emb(ids[0][mask[0]]).mean(0)
    matches = torch.allclose(vectors[0], unpadded_mean)
    print(f"Row 0 equals unpadded mean: {matches}")

    pad_ids = torch.full((1, 5), tok.pad_id, dtype=torch.long)
    pad_mask = pad_ids != tok.pad_id
    pad_embeddings = pool.emb(pad_ids) * pad_mask[..., None]
    without_clamp = pad_embeddings.sum(1) / pad_mask.sum(1, keepdim=True)
    print(f"All PAD without clamp: {without_clamp.detach()}")
    print(f"All PAD with MeanPool: {pool(pad_ids).detach()}")


if __name__ == "__main__":
    main()
