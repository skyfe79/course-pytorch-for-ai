import torch
import torch.nn.functional as F

from s10_vae.vae_fashion.config import LATENT_DIM, SEED, logits_shape


def reconstruction_per_sample(logits, target):
    return F.binary_cross_entropy_with_logits(
        logits, target, reduction="none"
    ).sum(dim=(1, 2, 3))


def kl_per_sample(mu, logvar):
    return -0.5 * (1 + logvar - mu.pow(2) - logvar.exp()).sum(dim=1)


def check_kl():
    with torch.inference_mode():
        mu = torch.zeros(4, LATENT_DIM)
        logvar = torch.zeros(4, LATENT_DIM)
        kl = kl_per_sample(mu, logvar)
        print(f"KL (mu=0): {kl.tolist()}")
        assert torch.all(kl == 0)
        mu = torch.full((4, LATENT_DIM), 0.5)
        kl = kl_per_sample(mu, logvar)
        print(f"KL (mu=0.5): {kl.tolist()}")
        assert torch.all(kl > 0)


def check_reconstruction():
    torch.manual_seed(SEED)
    with torch.inference_mode():
        logits = torch.randn(logits_shape(4))
        target = torch.rand(logits_shape(4))
        per_pixel = F.binary_cross_entropy_with_logits(
            logits, target, reduction="none"
        )
        print(f"BCE per pixel {tuple(per_pixel.shape)}")
        recon = reconstruction_per_sample(logits, target)
        print(f"recon per sample {tuple(recon.shape)}")
        assert recon.shape == (4,)


def main():
    check_kl()
    print()
    check_reconstruction()


if __name__ == "__main__":
    main()
