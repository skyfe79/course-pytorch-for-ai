import torch

from common.linalg_tools import (
    load_image_as_tensor,
    pca_fit,
    pca_project,
    pca_reconstruct,
    svd_rank_k,
)
from common.seed import set_seed


def main():
    set_seed(0)
    mix = torch.randn(5, 5, dtype=torch.float64)
    offset = torch.tensor([10., -5., 3., 0.5, 7.], dtype=torch.float64)
    X = torch.randn(200, 5, dtype=torch.float64) @ mix + offset
    k = 2

    mean, components, explained = pca_fit(X, k)
    Z = pca_project(X, mean, components)
    ratio = explained / explained.sum()
    print(f"{Z.shape=}")
    print(f"{explained[:k]=}")
    print(f"{ratio[:k]=}")

    Xc = X - mean
    n = Xc.shape[0]
    cov = Xc.T @ Xc / (n - 1)
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.flip(0)
    evecs = evecs.flip(1)
    components_eigh = evecs[:, :k].T
    print(f"{torch.allclose(explained, evals)=}")

    P_svd = components.T @ components
    P_eigh = components_eigh.T @ components_eigh
    projector_gap = (P_svd - P_eigh).abs().max()
    print(f"{projector_gap=}")

    recon_svd = pca_reconstruct(Z, mean, components)
    recon_eigh = (Xc @ components_eigh.T) @ components_eigh + mean
    recon_gap = (recon_svd - recon_eigh).abs().max()
    print(f"{recon_gap=}")

    rank_gap = (
        svd_rank_k(X - mean, k)
        - (pca_reconstruct(Z, mean, components) - mean)
    ).abs().max()
    print(f"{rank_gap=}")

    image = load_image_as_tensor("assets/photos/gyeongbokgung_pond.jpg")
    print(f"{image.shape=}")
    print(f"{image.dtype=}")
    approx = svd_rank_k(image, 20)
    print(f"{approx.shape=}")


if __name__ == "__main__":
    main()
