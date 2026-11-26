import torch


def get_batch(data, batch_size, block_size, generator=None):
    starts = torch.randint(
        0, len(data) - block_size, (batch_size,), generator=generator
    )
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y
