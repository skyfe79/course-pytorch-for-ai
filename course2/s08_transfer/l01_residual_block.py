import torch
from torch import nn

from common.seed import set_seed


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = x + self.block(x)
        return torch.relu(out)


def check_shapes() -> None:
    set_seed(0)
    model = ResidualBlock(16)
    x = torch.zeros(1, 16, 8, 8)
    out = model(x)
    print(f"input shape: {tuple(x.shape)}")
    print(f"output shape: {tuple(out.shape)}")
    print(f"shapes equal: {x.shape == out.shape}")


def show_shape_mismatch() -> None:
    branch = nn.Sequential(
        nn.Conv2d(16, 32, 3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(32),
    )
    x = torch.zeros(1, 16, 8, 8)
    out = branch(x)
    print(f"input shape: {tuple(x.shape)}")
    print(f"branch output shape: {tuple(out.shape)}")
    try:
        x + branch(x)
    except RuntimeError as error:
        print(f"RuntimeError: {error}")


def show_torchvision_downsample() -> None:
    from torchvision.models import resnet18

    model = resnet18(weights=None)
    print(f"layer1[0].downsample: {model.layer1[0].downsample}")
    print("layer2[0].downsample:")
    print(model.layer2[0].downsample)


def main() -> None:
    check_shapes()
    print()
    show_shape_mismatch()
    print()
    show_torchvision_downsample()


if __name__ == "__main__":
    main()
