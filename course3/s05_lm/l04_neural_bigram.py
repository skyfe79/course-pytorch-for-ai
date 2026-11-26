import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.l03_bigram_counts import (
    OFFSET,
    count_pairs,
    mean_nll,
    smoothed_log_probs,
)


class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.zeros_(self.table.weight)

    def forward(self, idx):
        return self.table(idx)


def get_batch(ids, batch_size):
    positions = torch.randint(len(ids) - 1, (batch_size,))
    x = ids[positions]
    y = ids[positions + 1]
    return x, y


def train_model(model, train_ids):
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=0.03, weight_decay=0.0
    )
    model.train()
    print("\nTraining on random pairs:")
    for step in range(1, 2001):
        x, y = get_batch(train_ids, 8192)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 250 == 0:
            print(f"Step {step:4d}: batch cross entropy = {loss.item():.4f}")


def stream_loss(model, ids, chunk_size=8192):
    total_loss = 0.0
    pair_count = len(ids) - 1
    with torch.inference_mode():
        for start in range(0, pair_count, chunk_size):
            end = min(start + chunk_size, pair_count)
            logits = model(ids[start:end])
            targets = ids[start + 1:end + 1]
            total_loss += F.cross_entropy(
                logits, targets, reduction="sum"
            ).item()
    return total_loss / pair_count


def compare_models(model, train_ids, val_ids, tok):
    model.eval()
    chars = tok.vocab[OFFSET:]
    counts = count_pairs(train_ids - OFFSET, len(chars))
    log_probs = smoothed_log_probs(counts, 1.0)
    count_probs = log_probs.exp()
    with torch.inference_mode():
        learned = F.softmax(model.table.weight, dim=1)
    special_mass = learned[OFFSET:, :OFFSET].sum(dim=1).max().item()
    learned_chars = learned[OFFSET:, OFFSET:]
    difference = (learned_chars - count_probs).abs()
    print("\nProbability table comparison (count alpha=1.0):")
    print(f"Learned full table shape: {tuple(learned.shape)}")
    print(f"Character block shape: {tuple(learned_chars.shape)}")
    print(f"Max special-token mass over character rows: {special_mass:.6f}")
    print(f"Max absolute character-block difference: {difference.max():.6f}")
    print(f"Mean absolute character-block difference: {difference.mean():.6f}")
    worst_row, worst_col = divmod(difference.argmax().item(), len(chars))
    row_total = counts[worst_row].sum().item()
    print(
        f"Largest gap: {chars[worst_row]!r} -> {chars[worst_col]!r}, "
        f"learned {learned_chars[worst_row, worst_col]:.4f}, "
        f"count {count_probs[worst_row, worst_col]:.4f}"
    )
    print(f"Times {chars[worst_row]!r} appears as previous char: {row_total}")

    row = chars.index("t")
    for name, probs in [("learned", learned_chars), ("count", count_probs)]:
        values, indices = probs[row].topk(3)
        entries = [
            f"{chars[index]!r}: {value:.4f}"
            for value, index in zip(values.tolist(), indices.tolist())
        ]
        print(f"Top 3 after 't' ({name}): {', '.join(entries)}")

    print("\nMean next-token losses:")
    print(f"{'Stream':>8} {'Learned CE':>12} {'Count NLL':>12}")
    for name, ids in [("Train", train_ids), ("Val", val_ids)]:
        learned_loss = stream_loss(model, ids)
        count_loss = mean_nll(log_probs, ids - OFFSET).item()
        print(f"{name:>8} {learned_loss:12.4f} {count_loss:12.4f}")


def main():
    set_seed(0)
    torch.set_num_threads(1)
    tok = load_tokenizers()["en_char"]
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    val_text = Path("data/shakespeare_val.txt").read_text(encoding="utf-8")
    train_ids = torch.tensor(tok.encode(train_text))
    val_ids = torch.tensor(tok.encode(val_text))
    vocab_size = len(tok)
    print(f"Full vocabulary size: {vocab_size}")
    print(f"Train tokens: {len(train_ids)}, val tokens: {len(val_ids)}")

    model = BigramLM(vocab_size)
    example = torch.stack((train_ids[:8], train_ids[8:16]))
    logits = model(example)
    print(f"Input shape: {tuple(example.shape)}")
    print(f"Output logits shape: {tuple(logits.shape)}")
    token_id = example[0, 0].item()
    matches = torch.equal(logits[0, 0], model.table.weight[token_id])
    print(f"Output row equals embedding row for ID {token_id}: {matches}")

    x, y = get_batch(train_ids, 256)
    initial_loss = F.cross_entropy(model(x), y)
    print(f"Initial cross entropy: {initial_loss.item():.4f}")
    print(f"Uniform loss (ln V = ln {vocab_size}): {math.log(vocab_size):.4f}")

    train_model(model, train_ids)
    compare_models(model, train_ids, val_ids, tok)


if __name__ == "__main__":
    main()
