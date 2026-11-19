import torch
import torch.nn.functional as F

from s10_vae.vae_fashion.config import (
    BATCH_SIZE,
    BETA,
    LATENT_DIM,
    SEED,
    logits_shape,
    mu_shape,
)
from s10_vae.vae_fashion.model import VAE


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


def vae_loss(logits, target, mu, logvar, beta):
    recon = reconstruction_per_sample(logits, target)
    kl = kl_per_sample(mu, logvar)
    loss = (recon + beta * kl).mean()
    return loss, recon.mean(), kl.mean()


def check_vae_loss():
    torch.manual_seed(SEED)
    with torch.inference_mode():
        logits = torch.randn(logits_shape(BATCH_SIZE))
        target = torch.rand(logits_shape(BATCH_SIZE))
        mu = torch.randn(mu_shape(BATCH_SIZE))
        logvar = torch.randn(mu_shape(BATCH_SIZE))
        recon = reconstruction_per_sample(logits, target)
        kl = kl_per_sample(mu, logvar)
        print(f"recon per sample {tuple(recon.shape)}")
        print(f"KL per sample {tuple(kl.shape)}")
        loss, recon_mean, kl_mean = vae_loss(
            logits, target, mu, logvar, BETA
        )
        print(f"loss shape {loss.shape}")
        print(f"loss {loss.item():.4f}")
        print(f"recon mean {recon_mean.item():.4f}")
        print(f"KL mean {kl_mean.item():.4f}")
        assert loss.shape == torch.Size([])


def make_vae_step_fn(beta=BETA):
    def step_fn(model, batch, device):
        images, _ = batch
        images = images.to(device)
        logits, mu, logvar = model(images)
        loss, recon, kl = vae_loss(logits, images, mu, logvar, beta)
        return loss, {"recon": recon.item(), "kl": kl.item()}

    return step_fn


def check_step_fn():
    torch.manual_seed(SEED)
    model = VAE()
    batch = (
        torch.rand(4, 1, 28, 28),
        torch.zeros(4, dtype=torch.long),
    )
    device = "cpu"
    with torch.inference_mode():
        step_fn = make_vae_step_fn()
        loss, metrics = step_fn(model, batch, device)
        print(f"step loss {loss.item():.4f}")
        print(f"metrics recon {metrics['recon']:.4f}")
        print(f"metrics kl {metrics['kl']:.4f}")
        torch.testing.assert_close(
            loss, torch.tensor(metrics["recon"] + BETA * metrics["kl"])
        )
        print("step_fn contract OK.")


def main():
    check_kl()
    print()
    check_reconstruction()
    print()
    check_vae_loss()
    print()
    check_step_fn()


if __name__ == "__main__":
    main()
