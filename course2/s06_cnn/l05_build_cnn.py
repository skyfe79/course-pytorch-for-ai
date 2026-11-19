import torch
from torch import nn


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
    )


def check_block() -> None:
    x = torch.zeros(1, 1, 28, 28)
    block = conv_block(1, 16)
    y = block(x)
    print(f"Input shape: {tuple(x.shape)}")
    print(f"conv_block output shape: {tuple(y.shape)}")
    print(f"Conv2d bias is None: {block[0].bias is None}")


def main() -> None:
    check_block()


if __name__ == "__main__":
    main()
