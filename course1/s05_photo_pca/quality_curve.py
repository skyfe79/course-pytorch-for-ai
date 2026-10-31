import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.linalg_tools import load_image_as_tensor


def relative_error(original, approx):
    return torch.linalg.norm((original - approx).flatten()) / torch.linalg.norm(
        original.flatten()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path", nargs="?", default="assets/photos/gyeongbokgung_pond.jpg"
    )
    args = parser.parse_args()

    image = load_image_as_tensor(args.path)
    U, S, Vh = torch.linalg.svd(image, full_matrices=False)
    print(f"{image.shape=}")
    print(f"{S.shape=}")

    ks = range(1, S.shape[-1] + 1)
    errors = []
    for k in ks:
        approx = U[..., :k] * S[..., None, :k] @ Vh[..., :k, :]
        errors.append(relative_error(image, approx))
    errors = torch.stack(errors)

    energy = (S**2).sum(dim=0).cumsum(dim=-1) / (S**2).sum()
    expected_errors = (1 - energy).clamp(min=0).sqrt()
    max_difference = (errors - expected_errors).abs().max()

    for k in (1, 5, 20, 50):
        if k <= S.shape[-1]:
            print(f"{k=}, error={errors[k - 1]:.4f}, energy={energy[k - 1]:.4f}")
    print(f"{max_difference=:.3e}")

    fig, ax = plt.subplots()
    ax.plot(ks, errors.numpy(), label="Relative reconstruction error")
    ax.plot(ks, energy.numpy(), label="Kept energy ratio")
    for k in (5, 20, 50):
        ax.axvline(k, color="gray", linestyle=":")
    ax.set_xlabel("Rank k")
    ax.set_ylabel("Error / energy ratio")
    ax.set_ylim(0, 1)
    ax.legend()
    fig.tight_layout()

    out = Path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "quality_vs_k.png"
    fig.savefig(path)
    print(f"saved {path}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
