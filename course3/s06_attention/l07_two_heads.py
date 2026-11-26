import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed


T, D, C = 8, 16, 64


def make_batch(n):
    content = torch.randn(n, T, D)
    mark_pos = torch.randint(0, T - 2, (n,))
    marked = torch.zeros(n, T, dtype=torch.long)
    rows = torch.arange(n)
    marked[rows, mark_pos] = 1
    target = torch.cat(
        [content[:, T - 2], content[rows, mark_pos]], dim=-1
    )
    return content, marked, target, mark_pos


class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.head_size = head_size
        self.query = nn.Linear(C, head_size, bias=False)
        self.key = nn.Linear(C, head_size, bias=False)
        self.value = nn.Linear(C, head_size, bias=False)

    def forward(self, x):
        q = self.query(x[:, -1:])
        k = self.key(x)
        v = self.value(x)
        scores = q @ k.transpose(-2, -1)
        wei = F.softmax(scores / math.sqrt(self.head_size), dim=-1)
        return wei @ v, wei


class HeadsModel(nn.Module):
    def __init__(self, n_heads):
        super().__init__()
        self.embed = nn.Linear(D, C)
        self.mark = nn.Embedding(2, C)
        self.pos = nn.Embedding(T, C)
        self.heads = nn.ModuleList(
            [Head(C // n_heads) for _ in range(n_heads)]
        )
        self.proj = nn.Linear(C, C)
        self.readout = nn.Linear(C, 2 * D)

    def forward(self, content, marked):
        x = (
            self.embed(content)
            + self.mark(marked)
            + self.pos(torch.arange(T))
        )
        outs, weis = zip(*[head(x) for head in self.heads])
        out = torch.cat(outs, dim=-1)[:, 0]
        return self.readout(self.proj(out)), weis


def qkv_param_count(model):
    return sum(
        layer.weight.numel()
        for head in model.heads
        for layer in [head.query, head.key, head.value]
    )


def pick_positions(content, pred):
    return ((content - pred[:, None]) ** 2).sum(dim=-1).argmin(dim=-1)


def train(model, steps):
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(steps):
        content, marked, target, _ = make_batch(256)
        pred, _ = model(content, marked)
        loss = F.mse_loss(pred, target)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss.item()


def main():
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)

    for n_heads in [1, 2]:
        set_seed(1337)
        model = HeadsModel(n_heads)
        final_loss = train(model, 2000)
        model.eval()
        with torch.no_grad():
            content, marked, target, mark_pos = make_batch(5000)
            pred, weis = model(content, marked)
            prev_correct = pick_positions(content, pred[:, :D]) == T - 2
            mark_correct = pick_positions(content, pred[:, D:]) == mark_pos
            prev_acc = prev_correct.float().mean().item()
            mark_acc = mark_correct.float().mean().item()
            both_acc = (prev_correct & mark_correct).float().mean().item()
            prev_mse = F.mse_loss(pred[:, :D], target[:, :D]).item()
            mark_mse = F.mse_loss(pred[:, D:], target[:, D:]).item()

        if n_heads == 2:
            print()
        print(
            f"heads={n_heads}  head_size={C // n_heads}  "
            f"qkv params={qkv_param_count(model)}"
        )
        print(f"final train loss: {final_loss:.4f}")
        print(f"previous: acc={prev_acc:.4f}  mse={prev_mse:.4f}")
        print(f"marked:   acc={mark_acc:.4f}  mse={mark_mse:.4f}")
        print(f"both correct: {both_acc:.4f}")
        for i, wei in enumerate(weis):
            print(f"head {i} weights: {wei[0, 0]}")
        print(f"marked position of sample 0: {mark_pos[0].item()}")


if __name__ == "__main__":
    main()
