import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers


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


if __name__ == "__main__":
    main()
