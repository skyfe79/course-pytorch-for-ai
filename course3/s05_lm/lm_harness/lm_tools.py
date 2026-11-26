import math

import torch
import torch.nn.functional as F


def get_batch(data, batch_size, block_size, generator=None):
    starts = torch.randint(
        0, len(data) - block_size, (batch_size,), generator=generator
    )
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y


@torch.no_grad()
def evaluate_bpc(model, data, block_size, n_chars, bos_id=None):
    was_training = model.training
    model.eval()
    total = 0.0
    ignore_index = bos_id if bos_id is not None else -100
    for start in range(0, len(data) - 1, block_size):
        y = data[start + 1:start + block_size + 1]
        x = data[start:start + len(y)]
        logits = model(x[None])[0]
        total += F.cross_entropy(
            logits, y, reduction="sum", ignore_index=ignore_index
        ).item()
    model.train(was_training)
    return total / math.log(2) / n_chars
