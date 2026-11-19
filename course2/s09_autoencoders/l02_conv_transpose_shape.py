import torch
from torch import nn


def conv_out(h, k, s, p, d=1):
    return (h + 2 * p - d * (k - 1) - 1) // s + 1


def convt_out(h, k, s, p, d=1, op=0):
    return (h - 1) * s - 2 * p + d * (k - 1) + op + 1


def main():
    cases = [
        (7, 4, 2, 1, 0),
        (7, 3, 2, 1, 1),
        (7, 3, 2, 1, 0),
        (14, 4, 2, 1, 0),
        (7, 3, 1, 1, 0),
        (7, 3, 3, 1, 0),
        (7, 3, 3, 1, 2),
    ]
    print("ConvTranspose2d")
    print(
        f"{'h':>4} {'k':>3} {'s':>3} {'p':>3} {'op':>3} "
        f"{'formula':>8} {'actual':>8}"
    )
    for h, k, s, p, op in cases:
        conv = nn.ConvTranspose2d(1, 1, k, s, p, output_padding=op)
        actual = conv(torch.zeros(1, 1, h, h)).shape[-1]
        formula = convt_out(h, k, s, p, op=op)
        print(
            f"{h:>4} {k:>3} {s:>3} {p:>3} {op:>3} "
            f"{formula:>8} {actual:>8}"
        )

    print("\nConv2d: k=3, s=2, p=1")
    print(f"{'h':>4} {'formula':>8} {'actual':>8}")
    conv = nn.Conv2d(1, 1, 3, 2, 1)
    for h in (13, 14):
        actual = conv(torch.zeros(1, 1, h, h)).shape[-1]
        print(f"{h:>4} {conv_out(h, 3, 2, 1):>8} {actual:>8}")

    print(
        f"\nConvTranspose2d(8, 4, 4).weight.shape: "
        f"{nn.ConvTranspose2d(8, 4, 4).weight.shape}"
    )
    print(
        f"Conv2d(8, 4, 4).weight.shape: "
        f"{nn.Conv2d(8, 4, 4).weight.shape}"
    )


if __name__ == "__main__":
    main()
