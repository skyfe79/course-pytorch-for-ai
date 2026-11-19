import torch
from torch import nn


class VAEEncoder(nn.Module):
    def __init__(self, latent_dim=16):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1),
            nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.ReLU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7, latent_dim)

    def forward(self, x):
        h = self.conv(x)
        return self.fc_mu(h), self.fc_logvar(h)


def main():
    x = torch.rand(8, 1, 28, 28)
    encoder = VAEEncoder()
    mu, logvar = encoder(x)
    print(f"mu: {mu.shape}")
    print(f"logvar: {logvar.shape}")


if __name__ == "__main__":
    main()
