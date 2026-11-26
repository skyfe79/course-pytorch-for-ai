import torch


def get_batch(stream, batch_size, block_size, generator):
    starts = torch.randint(
        0, len(stream) - block_size, (batch_size,), generator=generator
    )
    x = torch.stack([stream[s:s + block_size] for s in starts])
    y = torch.stack([stream[s + 1:s + block_size + 1] for s in starts])
    return x, y


def check_small_stream():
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
    largest_start = len(stream) - block_size - 1
    print(f"  Largest possible start: {largest_start}")
    print(f"  Last y token index at that start: {largest_start + block_size}")
    print(f"  randint upper bound (exclusive): {len(stream) - block_size}")


def main():
    check_small_stream()


if __name__ == "__main__":
    main()
