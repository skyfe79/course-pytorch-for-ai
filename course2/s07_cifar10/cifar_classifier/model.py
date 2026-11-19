import torch
from torch import nn


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
    )


class CifarCNN(nn.Module):
    def __init__(self, num_classes: int = 10, dropout_p: float = 0.0) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32),
            nn.MaxPool2d(2),
            conv_block(32, 64),
            nn.MaxPool2d(2),
            conv_block(64, 128),
            nn.MaxPool2d(2),
        )
        with torch.no_grad():
            flat = self.features(torch.zeros(1, 3, 32, 32)).numel()
        layers = [nn.Flatten()]
        if dropout_p > 0:
            layers.append(nn.Dropout(dropout_p))
        layers.append(nn.Linear(flat, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def main() -> None:
    model = CifarCNN()
    model.eval()
    x = torch.zeros(1, 3, 32, 32)
    with torch.no_grad():
        for layer in model.features:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
        for layer in model.classifier:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
    assert tuple(x.shape) == (1, 10)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")


if __name__ == "__main__":
    main()
