import csv
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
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


def mask_mean_demo(batch, V, pad_id):
    mask = batch != pad_id
    print("\nPart C: boolean mask + mean")
    print("Mask (True = real token):")
    print(mask)
    print("Token counts:")
    print(mask.sum(1))
    d = 4
    embedding = nn.Embedding(V, d, padding_idx=pad_id)
    emb = embedding(batch)
    naive_mean = emb.mean(1)
    masked_mean = (emb * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    print("PAD embedding row:")
    print(embedding.weight[pad_id])
    pad_is_zero = torch.all(embedding.weight[pad_id] == 0).item()
    print(f"PAD row all zeros: {pad_is_zero}")
    print("Naive mean:")
    print(naive_mean)
    print("Masked mean:")
    print(masked_mean)
    shortest = mask.sum(1).argmin().item()
    unpadded_ids = batch[shortest][mask[shortest]]
    unpadded_mean = embedding(unpadded_ids).mean(0)
    masked_matches = torch.allclose(masked_mean[shortest], unpadded_mean)
    naive_matches = torch.allclose(naive_mean[shortest], unpadded_mean)
    print(f"Shortest masked == unpadded: {masked_matches}")
    print(f"Shortest naive == unpadded: {naive_matches}")
    return emb


def masked_loss_demo(batch, emb, V, pad_id):
    head = nn.Linear(emb.shape[-1], V)
    logits = head(emb)
    targets = torch.full_like(batch, pad_id)
    targets[:, :-1] = batch[:, 1:]
    counted_loss = F.cross_entropy(logits.view(-1, V), targets.view(-1))
    ignored_loss = F.cross_entropy(
        logits.view(-1, V), targets.view(-1), ignore_index=pad_id
    )
    per_position = F.cross_entropy(
        logits.view(-1, V), targets.view(-1), reduction="none"
    ).view_as(targets)
    target_mask = targets != pad_id
    manual_loss = per_position[target_mask].mean()
    print("\nPart D: next-character loss")
    print(f"Logits shape: {logits.shape}")
    print("Targets:")
    print(targets)
    print(f"Loss (PAD counted): {counted_loss.item():.4f}")
    print(f"Loss (PAD ignored): {ignored_loss.item():.4f}")
    print(f"Manual masked loss: {manual_loss.item():.4f}")
    matches = torch.allclose(ignored_loss, manual_loss)
    print(f"Ignored loss == manual masked loss: {matches}")
    print(f"All target positions: {targets.numel()}")
    print(f"Non-PAD target positions: {target_mask.sum().item()}")


def main():
    set_seed(0)
    torch.set_printoptions(precision=4)
    stoi, itos = build_nsmc_vocab()
    batch, pad_id = pad_demo(stoi)
    loader_demo(stoi)
    emb = mask_mean_demo(batch, len(itos), pad_id)
    masked_loss_demo(batch, emb, len(itos), pad_id)


if __name__ == "__main__":
    main()
