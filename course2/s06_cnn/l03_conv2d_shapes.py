import torch
from torch import nn


def show_weight_shapes() -> None:
    conv = nn.Conv2d(in_channels=3, out_channels=8, kernel_size=3)
    print(f"Weight shape: {tuple(conv.weight.shape)}")
    print(f"Bias shape: {tuple(conv.bias.shape)}")
    print(f"Parameter count: {sum(p.numel() for p in conv.parameters())}")
    print(f"One filter shape (all input channels): {tuple(conv.weight[0].shape)}")

    for in_channels, out_channels in [(1, 8), (3, 16)]:
        conv = nn.Conv2d(in_channels, out_channels, kernel_size=3)
        print(
            f"in_channels={in_channels}, out_channels={out_channels}: "
            f"weight shape={tuple(conv.weight.shape)}"
        )


def out_size(h, k, p=0, s=1):
    return (h + 2 * p - k) // s + 1


def check_output_sizes() -> None:
    for k, p, s in [(3, 1, 1), (3, 0, 1), (3, 1, 2), (3, 0, 2)]:
        conv = nn.Conv2d(1, 4, k, stride=s, padding=p)
        y = conv(torch.zeros(1, 1, 28, 28))
        expected = out_size(28, k, p, s)
        assert y.shape[-1] == expected
        assert y.shape[-2] == expected
        print(
            f"k={k}, p={p}, s={s}: formula={expected}, "
            f"output shape={tuple(y.shape)}"
        )
        if (k, p, s) == (3, 0, 2):
            quotient = (28 + 2 * p - k) / s
            print(f"Exact quotient: (28 + 0 - 3) / 2 = {quotient}")
    print("All cases matched the formula.")


def main() -> None:
    show_weight_shapes()
    check_output_sizes()


if __name__ == "__main__":
    main()
