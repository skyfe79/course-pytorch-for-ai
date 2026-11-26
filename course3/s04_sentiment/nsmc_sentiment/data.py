import csv
from pathlib import Path

import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, Dataset

from common.seed import set_seed
from s03_tokenizers.workbench.build import VOCAB_DIR
from s03_tokenizers.workbench.char_tokenizer import CharTokenizer


TOKENIZER = CharTokenizer.load(VOCAB_DIR / "ko_syllable.json")
PAD_ID = TOKENIZER.pad_id


def load_rows(split):
    if split not in ("train", "val", "test"):
        raise ValueError(f"Unknown split: {split!r}")
    path = Path(f"data/nsmc_{split}.tsv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return [(document, int(label)) for _, document, label in rows]


class NSMCDataset(Dataset):
    def __init__(self, rows, tokenizer):
        self.ids = [
            torch.tensor(tokenizer.encode(text), dtype=torch.long)
            for text, _ in rows
        ]
        self.labels = [label for _, label in rows]

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        return self.ids[index], self.labels[index]


def collate_fn(batch):
    ids, labels = zip(*batch)
    lengths = torch.tensor([len(x) for x in ids], dtype=torch.long)
    padded = pad_sequence(ids, batch_first=True, padding_value=PAD_ID)
    mask = padded != PAD_ID
    labels = torch.tensor(labels, dtype=torch.long)
    return padded, mask, lengths, labels


def make_loaders(batch_size=128):
    train_dataset = NSMCDataset(load_rows("train"), TOKENIZER)
    val_dataset = NSMCDataset(load_rows("val"), TOKENIZER)
    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_dataset, batch_size=batch_size, shuffle=False,
        collate_fn=collate_fn,
    )
    return train_loader, val_loader, TOKENIZER


def main():
    set_seed(0)
    train_loader, val_loader, tokenizer = make_loaders(batch_size=4)
    print(f"train rows: {len(train_loader.dataset)}")
    print(f"val rows: {len(val_loader.dataset)}")
    print(f"vocabulary size: {len(tokenizer)}, PAD_ID: {PAD_ID}")
    padded, mask, lengths, labels = next(iter(train_loader))
    print(f"padded.shape: {padded.shape}")
    print(f"mask.shape: {mask.shape}")
    print(f"lengths: {lengths.tolist()}")
    print(f"labels: {labels.tolist()}")
    print(f"padded[0]: {padded[0].tolist()}")
    print(f"mask[0]: {mask[0].int().tolist()}")
    unk_count = sum(
        (ids == tokenizer.unk_id).sum().item()
        for ids in val_loader.dataset.ids
    )
    print(f"val <UNK> tokens: {unk_count}")


if __name__ == "__main__":
    main()
