import torch
from torch import nn
from torch.distributions import Normal, kl_divergence

from common.seed import set_seed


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


def kl_closed_form(mu, logvar):
    return -0.5 * (1 + logvar - mu**2 - logvar.exp()).sum(dim=1)


def main():
    torch.set_printoptions(precision=4)
    x = torch.rand(8, 1, 28, 28)
    encoder = VAEEncoder()
    mu, logvar = encoder(x)
    print(f"mu: {mu.shape}")
    print(f"logvar: {logvar.shape}")

    set_seed(42)
    mu = torch.randn(4, 16)
    logvar = torch.randn(4, 16)
    mine = kl_closed_form(mu, logvar)
    std = torch.exp(0.5 * logvar)
    ref = kl_divergence(
        Normal(mu, std),
        Normal(torch.zeros_like(mu), torch.ones_like(std)),
    ).sum(dim=1)
    torch.testing.assert_close(mine, ref)
    print(f"mine: {mine}")
    print(f"ref:  {ref}")
    print("assert_close: passed")
    print(f"mine.shape: {mine.shape}")
    baseline = kl_closed_form(torch.zeros(4, 16), torch.zeros(4, 16))
    print(f"baseline: {baseline}")
    print(f"all zero: {(baseline == 0).all().item()}")


if __name__ == "__main__":
    main()
