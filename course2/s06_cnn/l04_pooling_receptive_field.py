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


def main() -> None:
    show_pooling()


if __name__ == "__main__":
    main()
