import torch

from s10_vae.vae_fashion.config import SEED, logits_shape, mu_shape
from s10_vae.vae_fashion.model import VAE


def check_shapes(model, x):
    batch_size = x.shape[0]
    with torch.inference_mode():
        mu, logvar = model.encode(x)
        assert mu.shape == mu_shape(batch_size), (
            f"mu: expected {mu_shape(batch_size)}, got {tuple(mu.shape)}"
        )
        assert logvar.shape == mu_shape(batch_size), (
            f"logvar: expected {mu_shape(batch_size)}, "
            f"got {tuple(logvar.shape)}"
        )
        logits = model.decode(mu)
        assert logits.shape == logits_shape(batch_size), (
            f"logits: expected {logits_shape(batch_size)}, "
            f"got {tuple(logits.shape)}"
        )
        out = model(x)
        assert isinstance(out, tuple), (
            f"out: expected tuple, got {type(out).__name__}"
        )
        assert len(out) == 3, (
            f"out: expected tuple of length 3, got length {len(out)}"
        )
        logits, mu, logvar = out
        assert mu.shape == mu_shape(batch_size), (
            f"mu: expected {mu_shape(batch_size)}, got {tuple(mu.shape)}"
        )
        assert logvar.shape == mu_shape(batch_size), (
            f"logvar: expected {mu_shape(batch_size)}, "
            f"got {tuple(logvar.shape)}"
        )
        assert logits.shape == logits_shape(batch_size), (
            f"logits: expected {logits_shape(batch_size)}, "
            f"got {tuple(logits.shape)}"
        )
        assert (logits < 0).any() or (logits > 1).any(), (
            "decoder must return logits, not sigmoid probabilities"
        )
    print(
        f"shape test passed: mu {tuple(mu.shape)}, "
        f"logvar {tuple(logvar.shape)}, logits {tuple(logits.shape)}"
    )


def main():
    torch.manual_seed(SEED)
    device = "cpu"
    model = VAE().to(device)
    x = torch.zeros(8, 1, 28, 28, device=device)
    check_shapes(model, x)


if __name__ == "__main__":
    main()
