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


if __name__ == "__main__":
    main()
