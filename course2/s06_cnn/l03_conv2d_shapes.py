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


def main() -> None:
    show_weight_shapes()


if __name__ == "__main__":
    main()
