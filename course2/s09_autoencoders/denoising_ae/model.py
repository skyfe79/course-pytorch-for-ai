import torch
from torch import nn

from common.seed import set_seed


class DenoisingAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():
    set_seed(0)
    model = DenoisingAE()
    x = torch.rand(8, 1, 28, 28)
    print(f"input: {x.shape}")
    with torch.inference_mode():
        features = x
        for name, layers in (
            ("encoder", model.encoder), ("decoder", model.decoder)
        ):
            for layer in layers:
                features = layer(features)
                if isinstance(layer, (nn.Conv2d, nn.ConvTranspose2d)):
                    print(f"{name} {type(layer).__name__}: {features.shape}")
        out = model(x)
    print(f"output shape matches input: {out.shape == x.shape}")
    print(f"output inside [0, 1]: {bool(((out >= 0) & (out <= 1)).all())}")
    count = sum(parameter.numel() for parameter in model.parameters())
    print(f"parameters: {count}")


if __name__ == "__main__":
    main()
