from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.nn import functional as F

from common.plotting import save_figure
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

    @torch.no_grad()
    def generate(self, start, steps, generator):
        tokens = start
        for _ in range(steps):
            logits = self(tokens[:, -1:])[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, 1, generator=generator)
            tokens = torch.cat((tokens, next_token), dim=1)
        return tokens


def position_losses(model, x, y):
    logits = model(x)
    return F.cross_entropy(
        logits.reshape(-1, logits.size(-1)),
        y.reshape(-1),
        reduction="none",
    ).reshape(y.shape)


def train_model(model, train_stream, batch_size, block_size, generator):
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.03)
    model.train()
    steps = 400
    for step in range(1, steps + 1):
        x, y = get_batch(train_stream, batch_size, block_size, generator)
        loss = position_losses(model, x, y).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step == 1 or step % 100 == 0:
            print(f"Step {step:3d}: train batch cross entropy = {loss:.4f}")


def main():
    set_seed(0)
    generator = torch.Generator().manual_seed(0)
    tok = load_tokenizers()["en_char"]
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    val_text = Path("data/shakespeare_val.txt").read_text(encoding="utf-8")
    train_stream = torch.tensor(tok.encode(train_text), dtype=torch.int64)
    val_stream = torch.tensor(tok.encode(val_text), dtype=torch.int64)
    print(f"Vocabulary size: {len(tok)}")
    print(f"Train tokens: {len(train_stream)}, val tokens: {len(val_stream)}")

    batch_size, block_size, eval_size = 64, 32, 512
    model = BigramLM(len(tok))
    train_model(model, train_stream, batch_size, block_size, generator)

    model.eval()
    with torch.no_grad():
        val_x, val_y = get_batch(
            val_stream, eval_size, block_size, generator
        )
        loss_true = position_losses(model, val_x, val_y)
        gen = model.generate(val_x[:, :1], block_size, generator)
        loss_gen = position_losses(model, gen[:, :-1], gen[:, 1:])
        true_curve = loss_true.mean(dim=0)
        gen_curve = loss_gen.mean(dim=0)

    print(f"\nValidation x: {tuple(val_x.shape)}, y: {tuple(val_y.shape)}")
    print(f"Generated tokens: {tuple(gen.shape)}")
    print(f"True-prefix loss shape: {tuple(loss_true.shape)}")
    print(f"Generated-prefix loss shape: {tuple(loss_gen.shape)}")
    print(f"Mean true-prefix cross entropy: {loss_true.mean():.4f}")
    print(f"Mean generated-prefix cross entropy: {loss_gen.mean():.4f}")
    print(f"\n{'Position':>8} {'True prefix':>14} {'Generated prefix':>18}")
    for position in range(block_size):
        print(
            f"{position + 1:8d} {true_curve[position]:14.4f} "
            f"{gen_curve[position]:18.4f}"
        )

    true_tokens = torch.cat((val_x[0, :1], val_y[0]))
    print(f"\nTrue text:      {tok.decode(true_tokens.tolist())!r}")
    print(f"Generated text: {tok.decode(gen[0].tolist())!r}")

    positions = range(1, block_size + 1)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(positions, true_curve.tolist(), label="True prefix")
    ax.plot(positions, gen_curve.tolist(), label="Generated prefix")
    ax.set_xlabel("Prediction position")
    ax.set_ylabel("Mean cross entropy (nats)")
    ax.set_title("Bigram LM: true and generated prefixes")
    ax.legend()
    fig.tight_layout()
    path = save_figure(fig, "outputs/s05_lm/l11_exposure_bias.png")
    print(f"\nSaved figure: {path}")


if __name__ == "__main__":
    main()
