from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import save_figure
from s10_vae.vae_fashion.config import CHECKPOINT_PATH, LATENT_DIM, SEED
from s10_vae.vae_fashion.model import VAE


OUTPUT_DIR = Path("outputs") / "vae_fashion"


def load_model(checkpoint_path, device):
    model = VAE().to(device)
    model.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    model.eval()
    return model


def load_test_images(n):
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    dataset = datasets.FashionMNIST(
        root="data", train=False, download=False, transform=transform
    )
    return torch.stack([dataset[i][0] for i in range(n)])


def reconstruct(model, images):
    with torch.inference_mode():
        mu, logvar = model.encode(images)
        logits = model.decode(mu)
    return torch.sigmoid(logits)


def save_grid(rows, path):
    n = rows[0].shape[0]
    fig, axes = plt.subplots(
        len(rows), n, figsize=(2 * n, 2 * len(rows)), squeeze=False
    )
    for row_index, images in enumerate(rows):
        for column in range(n):
            ax = axes[row_index, column]
            ax.imshow(images[column, 0], cmap="gray", vmin=0, vmax=1)
            ax.axis("off")
    fig.tight_layout()
    return save_figure(fig, path)


def sample_from_prior(model, n, seed, device):
    g = torch.Generator().manual_seed(seed)
    z = torch.randn(n, LATENT_DIM, generator=g).to(device)
    with torch.inference_mode():
        return torch.sigmoid(model.decode(z))


def main():
    device = get_device()
    model = load_model(CHECKPOINT_PATH, device)
    images = load_test_images(8).to(device)
    recons = reconstruct(model, images)
    path = save_grid(
        [images.cpu(), recons.cpu()], OUTPUT_DIR / "reconstructions.png"
    )
    print(f"saved reconstructions: {path}")
    repeated_recons = reconstruct(model, images)
    print(
        f"same reconstruction twice: {torch.equal(recons, repeated_recons)}"
    )

    samples = sample_from_prior(model, 16, SEED, device)
    path = save_grid(
        [samples[:8].cpu(), samples[8:].cpu()], OUTPUT_DIR / "samples.png"
    )
    print(f"saved samples: {path}")
    repeated_samples = sample_from_prior(model, 16, SEED, device)
    print(f"same seed, same samples: {torch.equal(samples, repeated_samples)}")


if __name__ == "__main__":
    main()
