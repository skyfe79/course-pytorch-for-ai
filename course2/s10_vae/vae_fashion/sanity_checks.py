import torch

from s10_vae.vae_fashion.config import BETA, SEED, logits_shape, mu_shape
from s10_vae.vae_fashion.loss import vae_loss
from s10_vae.vae_fashion.model import VAE
from s10_vae.vae_fashion.train import build_loaders, build_optimizer


OVERFIT_RATIO = 0.6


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


def load_batch(size):
    train_loader, _ = build_loaders(quick=True)
    images, _ = next(iter(train_loader))
    return images[:size]


def initial_loss(model, x):
    with torch.inference_mode():
        logits, mu, logvar = model(x)
        return vae_loss(logits, x, mu, logvar, BETA)


def check_initial_loss(model):
    images = load_batch(64)
    losses = []
    print(f"{'batch':>5}  {'loss':>10}  {'recon':>10}  {'kl':>10}")
    for batch_size in (8, 64):
        torch.manual_seed(SEED)
        loss, recon, kl = initial_loss(model, images[:batch_size])
        assert torch.isfinite(loss), (
            f"initial loss for batch {batch_size} is not finite: "
            "check logvar and exp in the model"
        )
        losses.append(loss.item())
        print(
            f"{batch_size:>5}  {loss.item():>10.4f}  "
            f"{recon.item():>10.4f}  {kl.item():>10.4f}"
        )
    ratio = losses[1] / losses[0]
    assert 0.5 <= ratio <= 2.0, (
        f"batch 64 / batch 8 loss ratio is {ratio:.4f}: "
        "batch-size division may be missing"
    )
    print("initial loss is finite and does not scale with batch size")


def check_overfit_one_batch(
    steps=200, batch_size=32, seed=SEED, verbose=True,
):
    torch.manual_seed(seed)
    device = "cpu"
    model = VAE().to(device)
    x = load_batch(batch_size).to(device)
    optimizer = build_optimizer(model)
    model.train()
    losses = []
    for step in range(steps):
        logits, mu, logvar = model(x)
        loss, _, _ = vae_loss(logits, x, mu, logvar, BETA)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
        if verbose and (step % 50 == 0 or step == steps - 1):
            print(f"step {step:>3}  loss {loss.item():.4f}")
    ratio = losses[-1] / losses[0]
    assert losses[-1] < OVERFIT_RATIO * losses[0], (
        f"one-batch loss ratio: expected < {OVERFIT_RATIO}, "
        f"got {ratio:.4f}; check learning rate, loss sign, "
        "and parameters passed to the optimizer"
    )
    if verbose:
        print(
            f"one-batch overfit passed: {losses[0]:.4f} -> "
            f"{losses[-1]:.4f}, ratio {ratio:.4f}"
        )
    return losses


def main():
    torch.manual_seed(SEED)
    device = "cpu"
    model = VAE().to(device)
    x = torch.zeros(8, 1, 28, 28, device=device)
    check_shapes(model, x)
    print()
    check_initial_loss(model)
    print()
    losses = check_overfit_one_batch()
    repeated_losses = check_overfit_one_batch(verbose=False)
    assert losses == repeated_losses, (
        "same seed on CPU produced different loss curves"
    )
    print("same seed, same device: same curve")
    print()
    print("all sanity checks passed")


if __name__ == "__main__":
    main()
