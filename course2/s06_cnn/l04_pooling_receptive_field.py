import torch
from torch import nn


def show_pooling() -> None:
    x = torch.arange(16.).reshape(1, 1, 4, 4)
    max_pool = nn.MaxPool2d(2)
    avg_pool = nn.AvgPool2d(2)
    print(f"Input:\n{x}")
    print(f"Input shape: {tuple(x.shape)}")

    for name, pool in [("MaxPool2d", max_pool), ("AvgPool2d", avg_pool)]:
        y = pool(x)
        print(f"{name} output:\n{y}")
        print(f"{name} output shape: {tuple(y.shape)}")
        print(f"{name} kernel size={pool.kernel_size}, default stride={pool.stride}")
        print(f"{name} parameter count: {sum(p.numel() for p in pool.parameters())}")

    odd_x = torch.zeros(1, 1, 7, 7)
    odd_y = max_pool(odd_x)
    print(f"7x7 input shape: {tuple(odd_x.shape)}")
    print(f"7x7 MaxPool2d output shape: {tuple(odd_y.shape)}")
    print("floor((7 - 2) / 2) + 1 = 3; the last row and column are dropped.")


def receptive_field(layers: list[tuple[str, int, int]]) -> list[int]:
    r, jump = 1, 1
    fields: list[int] = []
    print(f"{'Layer':<10} {'r':>5} {'jump':>5}")
    for name, k, s in layers:
        r += (k - 1) * jump
        jump *= s
        fields.append(r)
        print(f"{name:<10} {r:>5} {jump:>5}")
    return fields


def main() -> None:
    show_pooling()

    print("\nReceptive field with pooling:")
    with_pooling = receptive_field(
        [("conv3", 3, 1), ("conv3", 3, 1), ("pool2", 2, 2), ("conv3", 3, 1)]
    )
    assert with_pooling == [3, 5, 6, 10]

    print("\nReceptive field without pooling:")
    without_pooling = receptive_field([("conv3", 3, 1)] * 4)
    assert without_pooling == [3, 5, 7, 9]
    print(
        f"Final receptive fields: with pooling={with_pooling[-1]} "
        f"vs without pooling={without_pooling[-1]}"
    )


if __name__ == "__main__":
    main()
