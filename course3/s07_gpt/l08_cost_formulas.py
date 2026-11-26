import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s07_gpt.l05_block import Block


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, block_size):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.Sequential(
            *[Block(d_model, n_heads) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok_emb(idx) + self.pos_emb(positions)
        x = self.blocks(x)
        return self.lm_head(self.ln_f(x))


def formula_params(n_layers, d_model, vocab_size, block_size):
    return (
        12 * n_layers * d_model * d_model
        + vocab_size * d_model
        + block_size * d_model
    )


def count_params(model):
    return sum(p.numel() for p in model.parameters())


def compare_formula(vocab_size, block_size):
    configs = [(2, 64), (4, 128), (6, 192), (8, 256), (12, 384)]
    course_params = 0
    print(
        f"{'L':>3} {'d':>4} {'formula':>12} {'actual':>12} "
        f"{'diff':>8} {'diff / actual':>14}"
    )
    for n_layers, d_model in configs:
        n_heads = d_model // 32
        model = TinyGPT(
            vocab_size, d_model, n_heads, n_layers, block_size
        )
        formula = formula_params(
            n_layers, d_model, vocab_size, block_size
        )
        actual = count_params(model)
        diff = actual - formula
        ratio = diff / actual * 100
        print(
            f"{n_layers:3d} {d_model:4d} {formula:12,d} {actual:12,d} "
            f"{diff:8,d} {ratio:13.2f}%"
        )
        if (n_layers, d_model) == (6, 192):
            course_params = actual
    return course_params


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def measure_step_time(
    model, device, batch_size, block_size, vocab_size, steps=5
):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    model.train()

    def train_step():
        batch = torch.randint(
            0, vocab_size, (batch_size, block_size + 1), device=device
        )
        x = batch[:, :-1]
        y = batch[:, 1:]
        logits = model(x)
        loss = F.cross_entropy(
            logits.view(-1, vocab_size), y.reshape(-1)
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    for _ in range(2):
        train_step()
    sync(device)
    start = time.perf_counter()
    for _ in range(steps):
        train_step()
    sync(device)
    elapsed = time.perf_counter() - start
    return elapsed / steps


def estimate_training_time(
    n_params, seconds_per_step, tokens_per_step, max_steps
):
    total_tokens = max_steps * tokens_per_step
    total_flops = 6 * n_params * total_tokens
    flops_per_s = 6 * n_params * tokens_per_step / seconds_per_step
    estimated_seconds = total_flops / flops_per_s
    print(f"Total tokens: {total_tokens:,}")
    print(f"Total FLOPs: {total_flops:.2e}")
    print(f"Estimated training time: {estimated_seconds / 60:.1f} min")
    return estimated_seconds


def main():
    set_seed(1337)
    vocab_size = 69
    block_size = 256
    n_params = compare_formula(vocab_size, block_size)
    print(
        "Parameter state (weight 4 + grad 4 + AdamW 8 = "
        f"16 bytes per parameter): {n_params * 16 / 1e6:.1f} MB"
    )

    device = get_device()
    model = TinyGPT(vocab_size, 192, 6, 6, block_size).to(device)
    batch_size = 32
    seconds_per_step = measure_step_time(
        model, device, batch_size, block_size, vocab_size
    )
    tokens_per_step = batch_size * block_size
    flops_per_step = 6 * n_params * tokens_per_step
    flops_per_s = flops_per_step / seconds_per_step
    print(f"Tokens per step: {tokens_per_step:,}")
    print(f"Seconds per step: {seconds_per_step:.3f}")
    print(f"FLOPs per step: {flops_per_step:.2e}")
    print(f"Measured FLOP/s: {flops_per_s:.2e}")
    max_steps = 5000
    estimate_training_time(
        n_params, seconds_per_step, tokens_per_step, max_steps
    )


if __name__ == "__main__":
    main()
