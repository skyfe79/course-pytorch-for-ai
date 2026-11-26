import csv
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from common.seed import set_seed
from s03_tokenizers.l03_char_tokenizer import load_nsmc_reviews
from s03_tokenizers.l04_special_tokens import SPECIALS, build_vocab, encode


def build_nsmc_vocab():
    train_text = "".join(load_nsmc_reviews("train"))
    stoi, itos = build_vocab(train_text)
    print(f"Specials: {SPECIALS}")
    print(f"Vocabulary size: {len(itos)}")
    return stoi, itos


def pad_demo(stoi):
    PAD_ID = stoi["<PAD>"]
    reviews = ["재밌다", "정말 좋다", "별로"]
    seqs = []
    print("\nPart A: pad_sequence")
    for review in reviews:
        ids = torch.tensor(encode(review, stoi), dtype=torch.long)
        seqs.append(ids)
        print(f"Review: {review!r}, length: {len(ids)}")
        print("IDs:")
        print(ids)
    batch = pad_sequence(seqs, batch_first=True, padding_value=PAD_ID)
    print(f"PAD_ID: {PAD_ID}")
    print(f"Batch shape: {batch.shape}")
    print("Batch:")
    print(batch)
    return batch, PAD_ID


def load_nsmc_rows(split, n):
    path = Path(f"data/nsmc_{split}.tsv")
    samples = []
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


class ReviewDataset(Dataset):
    def __init__(self, rows, stoi):
        self.samples = [
            (torch.tensor(encode(text, stoi), dtype=torch.long), label)
            for text, label in rows
        ]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        return self.samples[index]


def make_collate(pad_id):
    def collate_fn(samples):
        ids, labels = zip(*samples)
        lengths = torch.tensor([len(x) for x in ids])
        batch = pad_sequence(ids, batch_first=True, padding_value=pad_id)
        return batch, torch.tensor(labels), lengths

    return collate_fn


def loader_demo(stoi):
    ds = ReviewDataset(load_nsmc_rows("train", 8), stoi)
    print("\nPart B: collate_fn + DataLoader")
    print(f"Dataset size: {len(ds)}")
    try:
        next(iter(DataLoader(ds, batch_size=4)))
    except RuntimeError as e:
        message = str(e).splitlines()[0].strip()
        print(f"Default collate: {message}")
    collate_fn = make_collate(stoi["<PAD>"])
    loader = DataLoader(ds, batch_size=4, shuffle=False, collate_fn=collate_fn)
    x, y, lengths = next(iter(loader))
    print(f"x shape: {x.shape}")
    print(f"y shape: {y.shape}")
    print(f"lengths shape: {lengths.shape}")
    print("Labels:")
    print(y)
    print("Lengths:")
    print(lengths)


def main():
    set_seed(0)
    torch.set_printoptions(precision=4)
    stoi, itos = build_nsmc_vocab()
    batch, pad_id = pad_demo(stoi)
    loader_demo(stoi)


if __name__ == "__main__":
    main()
