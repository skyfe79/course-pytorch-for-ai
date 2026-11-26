import torch

from s05_lm.lm_harness.lm_tools import get_batch


def check_get_batch():
    stream = torch.arange(20)
    batch_size = 4
    block_size = 8
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(stream, batch_size, block_size, generator)
    print("Small stream:")
    print(f"  Stream: {stream.tolist()}")
    print(f"  x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
    for r in range(batch_size):
        print(f"  Row {r}: x = {x[r].tolist()}, y = {y[r].tolist()}")
    shifted = torch.equal(x[:, 1:], y[:, :-1])
    print(f"  y is x shifted one position left: {shifted}")


def main():
    check_get_batch()


if __name__ == "__main__":
    main()
