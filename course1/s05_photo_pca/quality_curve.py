import argparse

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


if __name__ == "__main__":
    main()
