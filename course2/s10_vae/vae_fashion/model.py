import torch
from torch import nn

from s10_vae.vae_fashion.config import (
    IMAGE_CHANNELS,
    LATENT_DIM,
    mu_shape,
)


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(IMAGE_CHANNELS, 32, 4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 4, stride=2, padding=1)
        self.flatten = nn.Flatten()
        self.fc_mu = nn.Linear(64 * 7 * 7, LATENT_DIM)
        self.fc_logvar = nn.Linear(64 * 7 * 7, LATENT_DIM)

    def forward(self, x):
        h = torch.relu(self.conv1(x))
        h = torch.relu(self.conv2(h))
        h = self.flatten(h)
        return self.fc_mu(h), self.fc_logvar(h)


def check_encoder():
    encoder = Encoder()
    x = torch.zeros(4, 1, 28, 28)
    with torch.inference_mode():
        h = torch.relu(encoder.conv1(x))
        print(f"conv1 {tuple(h.shape)}")
        h = torch.relu(encoder.conv2(h))
        print(f"conv2 {tuple(h.shape)}")
        h = encoder.flatten(h)
        print(f"flatten {tuple(h.shape)}")
        mu, logvar = encoder(x)
        print(f"mu {tuple(mu.shape)}")
        print(f"logvar {tuple(logvar.shape)}")
        assert mu.shape == mu_shape(4)
        assert logvar.shape == mu_shape(4)


def main():
    check_encoder()


if __name__ == "__main__":
    main()
