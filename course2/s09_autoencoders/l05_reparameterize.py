import torch
from torch.distributions import Normal

from common.seed import set_seed


def reparameterize(mu, logvar):
    std = torch.exp(0.5 * logvar)
    eps = torch.randn_like(std)
    return mu + std * eps


def main():
    set_seed(42)
    mu = torch.randn(4, 16, requires_grad=True)
    logvar = torch.randn(4, 16, requires_grad=True)
    z_direct = Normal(mu, torch.exp(0.5 * logvar)).sample()
    z_rep = reparameterize(mu, logvar)
    print(f"z_direct.shape: {z_direct.shape}")
    print(f"z_rep.shape: {z_rep.shape}")
    print(f"z_direct.requires_grad: {z_direct.requires_grad}")
    print(f"z_rep.requires_grad: {z_rep.requires_grad}")
    print(f"z_rep.grad_fn: {type(z_rep.grad_fn).__name__}")

    set_seed(0)
    z_a = reparameterize(mu, logvar)
    set_seed(0)
    eps = torch.randn_like(mu)
    z_b = mu + torch.exp(0.5 * logvar) * eps
    torch.testing.assert_close(z_a, z_b)
    print("same eps -> same z: passed")


if __name__ == "__main__":
    main()
