from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.l09_get_batch import get_batch


class BigramLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.table = nn.Embedding(vocab_size, vocab_size)
        nn.init.normal_(self.table.weight, mean=0.0, std=0.1)

    def forward(self, x):
        return self.table(x)


class StepRNNLM(nn.Module):
    def __init__(self, vocab_size, embedding_size=32, hidden_size=32):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_size)
        self.cell = nn.RNNCell(embedding_size, hidden_size)
        self.head = nn.Linear(hidden_size, vocab_size)

    def forward(self, x):
        batch_size, time_steps = x.shape
        h = torch.zeros(batch_size, self.cell.hidden_size)
        step_logits = []
        for t in range(time_steps):
            embedded = self.embedding(x[:, t])
            h = self.cell(embedded, h)
            step_logits.append(self.head(h))
        return torch.stack(step_logits, dim=1), len(step_logits)


def sequence_losses(logits, y):
    vocab_size = logits.shape[-1]
    flat_logits = logits.reshape(-1, vocab_size)
    flat_targets = y.reshape(-1)
    loss = F.cross_entropy(flat_logits, flat_targets)
    per_position = F.cross_entropy(
        flat_logits, flat_targets, reduction="none"
    ).reshape(y.shape)
    return loss, per_position


def show_teacher_forcing(x, y, logits):
    preds = logits.argmax(dim=-1)
    true_next_inputs = torch.equal(x[0, 1:], y[0, :-1])
    wrong = (preds[0, :-1] != x[0, 1:]).sum().item()
    print(f"Row 0: x[0, 1:] equals y[0, :-1]: {true_next_inputs}")
    print(
        f"Row 0: wrong predictions before next input: {wrong}/{x.size(1) - 1}"
    )
    print("Both models use true input tokens; predictions are not fed back.")


@torch.no_grad()
def main():
    set_seed(0)
    tok = load_tokenizers()["en_char"]
    text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    stream = torch.tensor(tok.encode(text), dtype=torch.int64)
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(stream, 4, 8, generator)
    print(f"Vocabulary size: {len(tok)}")
    print(f"x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")

    bigram = BigramLM(len(tok))
    bigram_logits = bigram(x)
    bigram_loss, bigram_positions = sequence_losses(bigram_logits, y)
    print(f"Bigram logits shape: {tuple(bigram_logits.shape)}")
    print(f"Bigram loss: {bigram_loss.item():.4f}")
    print(f"Bigram per-position loss shape: {tuple(bigram_positions.shape)}")
    bigram_row = ", ".join(f"{value:.4f}" for value in bigram_positions[0])
    print(f"Bigram row 0 losses: [{bigram_row}]")

    rnn = StepRNNLM(len(tok))
    rnn_logits, loop_steps = rnn(x)
    rnn_loss, rnn_positions = sequence_losses(rnn_logits, y)
    print(f"RNN per-step logits shape: {tuple(rnn_logits[:, 0].shape)}")
    print(f"RNN stacked logits shape: {tuple(rnn_logits.shape)}")
    print(f"RNN loop steps: {loop_steps}")
    print(f"RNN loss: {rnn_loss.item():.4f}")
    print(f"RNN per-position loss shape: {tuple(rnn_positions.shape)}")
    rnn_row = ", ".join(f"{value:.4f}" for value in rnn_positions[0])
    print(f"RNN row 0 losses: [{rnn_row}]")

    show_teacher_forcing(x, y, bigram_logits)


if __name__ == "__main__":
    main()
