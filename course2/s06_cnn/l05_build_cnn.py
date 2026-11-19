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


def build_cnn() -> nn.Sequential:
    features = nn.Sequential(
        conv_block(1, 16),
        nn.MaxPool2d(2),
        conv_block(16, 32),
        nn.MaxPool2d(2),
    )
    with torch.no_grad():
        flat = features(torch.zeros(1, 1, 28, 28)).numel()
    return nn.Sequential(features, nn.Flatten(), nn.Linear(flat, 10))


def check_shapes() -> None:
    model = build_cnn()
    model.eval()
    print(f"flat: {model[2].in_features}")
    x = torch.zeros(1, 1, 28, 28)
    with torch.no_grad():
        for layer in model[0]:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
        for layer in model[1:]:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
    assert tuple(x.shape) == (1, 10)


def main() -> None:
    check_block()
    check_shapes()


if __name__ == "__main__":
    main()
