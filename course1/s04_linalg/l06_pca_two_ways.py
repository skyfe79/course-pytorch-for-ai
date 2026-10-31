import torch

from common.seed import set_seed


def main():
    set_seed(0)
    mix = torch.randn(5, 5, dtype=torch.float64)
    offset = torch.tensor([10., -5., 3., 0.5, 7.], dtype=torch.float64)
    X = torch.randn(200, 5, dtype=torch.float64) @ mix + offset
    k = 2

    mean = X.mean(dim=0, keepdim=True)
    Xc = X - mean
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    components = Vh[:k]
    Z = Xc @ components.T

    print(f"{mean.shape=}")
    print(f"{Xc.shape=}")
    print(f"{U.shape=}")
    print(f"{S.shape=}")
    print(f"{Vh.shape=}")
    print(f"{Z.shape=}")

    n = Xc.shape[0]
    explained = S**2 / (n - 1)
    ratio = explained / explained.sum()
    print(f"{explained[:k]=}")
    print(f"{ratio[:k]=}")

    cov = Xc.T @ Xc / (n - 1)
    evals, evecs = torch.linalg.eigh(cov)
    evals = evals.flip(0)
    evecs = evecs.flip(1)
    components_eigh = evecs[:, :k].T
    print(f"{evals[:k]=}")
    print(f"{torch.allclose(explained, evals)=}")

    raw_close = torch.allclose(components, components_eigh)
    print(f"{raw_close=}")

    P_svd = components.T @ components
    P_eigh = components_eigh.T @ components_eigh
    projector_gap = (P_svd - P_eigh).abs().max()
    print(f"{projector_gap=}")

    recon_svd = Z @ components + mean
    recon_eigh = (Xc @ components_eigh.T) @ components_eigh + mean
    recon_gap = (recon_svd - recon_eigh).abs().max()
    print(f"{recon_gap=}")


if __name__ == "__main__":
    main()
