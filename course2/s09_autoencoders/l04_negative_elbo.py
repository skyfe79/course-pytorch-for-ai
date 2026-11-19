import torch
from torch.nn import functional as F

from common.seed import set_seed
from s09_autoencoders.l03_vae_kl import kl_closed_form


def vae_loss(logits, x, mu, logvar, beta=1.0):
    recon = F.binary_cross_entropy_with_logits(
        logits, x, reduction="sum"
    ) / x.shape[0]
    kl = kl_closed_form(mu, logvar).mean()
    return recon + beta * kl, recon, kl


def main():
    set_seed(42)
    x = torch.rand(64, 1, 28, 28)
    logits = torch.randn(64, 1, 28, 28)
    total = F.binary_cross_entropy_with_logits(logits, x, reduction="sum")
    per_sample = total / x.shape[0]
    ref = F.binary_cross_entropy_with_logits(
        logits, x, reduction="none"
    ).sum(dim=(1, 2, 3)).mean()
    torch.testing.assert_close(per_sample, ref)
    print(f"total: {total.item():.4f}")
    print(f"per_sample: {per_sample.item():.4f}")
    print(f"ref: {ref.item():.4f}")
    print("assert_close: passed")

    sum_over_8 = F.binary_cross_entropy_with_logits(
        logits[:8], x[:8], reduction="sum"
    )
    print(
        f"sum over 8: {sum_over_8.item():.4f} | "
        f"sum over 64: {total.item():.4f}"
    )
    print(f"ratio: {(total / sum_over_8).item():.4f}")

    mu = torch.randn(64, 16)
    logvar = torch.randn(64, 16)
    print(f"kl_closed_form.shape: {kl_closed_form(mu, logvar).shape}")
    loss, recon, kl = vae_loss(logits, x, mu, logvar)
    print(f"loss.shape: {loss.shape}")
    print(f"recon: {recon.item():.4f}")
    print(f"kl: {kl.item():.4f}")
    print(f"loss: {loss.item():.4f}")
    print(
        f"all finite: "
        f"{torch.isfinite(torch.stack((loss, recon, kl))).all().item()}"
    )
    beta4_loss, _, _ = vae_loss(logits, x, mu, logvar, beta=4.0)
    print(f"beta=4 loss: {beta4_loss.item():.4f}")


if __name__ == "__main__":
    main()
