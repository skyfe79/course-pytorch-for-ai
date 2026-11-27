import argparse
import math

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from common.train_loop import fit
from s05_lm.lm_harness.lm_tools import get_batch
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import TrainConfig, make_config
from s07_gpt.mini_gpt.model import GPT


class RandomBatches:
    def __init__(self, data, batch_size, block_size, steps, generator):
        self.data = data
        self.batch_size = batch_size
        self.block_size = block_size
        self.steps = steps
        self.generator = generator

    def __len__(self):
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            yield get_batch(
                self.data, self.batch_size, self.block_size, self.generator
            )


def lm_step_fn(model, batch, device):
    x, y = batch
    x, y = x.to(device), y.to(device)
    logits = model(x)
    loss = F.cross_entropy(
        logits.view(-1, logits.size(-1)), y.view(-1)
    )
    return loss, {}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--eval-interval", type=int, default=None)
    args = parser.parse_args()
    train_cfg = TrainConfig()
    if args.max_steps is None:
        args.max_steps = train_cfg.max_steps
    if args.eval_interval is None:
        args.eval_interval = train_cfg.eval_interval
    if args.max_steps < 1:
        parser.error("--max-steps must be positive")
    if args.eval_interval < 1:
        parser.error("--eval-interval must be positive")
    args.eval_interval = min(args.eval_interval, args.max_steps)
    return args


def main():
    args = parse_args()
    set_seed(0)
    device = get_device()
    _, train, _ = load_stream("en_char", "train")
    _, val, _ = load_stream("en_char", "val")
    config = make_config()
    train_cfg = TrainConfig()
    max_steps = args.max_steps
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_cfg.lr)
    gen = torch.Generator().manual_seed(0)
    val_gen = torch.Generator().manual_seed(1)
    val_batches = [
        get_batch(val, train_cfg.batch_size, config.block_size, val_gen)
        for _ in range(8)
    ]
    V = config.vocab_size
    print(f"ln(V) = ln({V}) = {math.log(V):.4f}")
    first_batch = get_batch(
        train, train_cfg.batch_size, config.block_size, gen
    )
    model.eval()
    with torch.no_grad():
        loss, _ = lm_step_fn(model, first_batch, device)
    print(f"step 0 | loss {loss:.4f}")
    model.train()
    gen.manual_seed(0)
    history = fit(
        model,
        RandomBatches(
            train, train_cfg.batch_size, config.block_size, max_steps, gen
        ),
        val_batches, optimizer, lm_step_fn, epochs=1, device=device,
    )
    row = history[-1]
    print(
        f"step {max_steps} | train loss {row['train_loss']:.4f} "
        f"| val loss {row['val_loss']:.4f}"
    )


if __name__ == "__main__":
    main()
