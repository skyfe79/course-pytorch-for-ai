import torch

from common.seed import set_seed


def main():
    v = torch.tensor([3., 4.])
    print(f"{torch.linalg.norm(v)=}")
    print(f"{torch.linalg.vector_norm(v, ord=1)=}")
    print(f"{torch.linalg.vector_norm(v, ord=float('inf'))=}")

    A = torch.tensor([[1., 2.], [3., 4.]])
    print(f"{torch.linalg.matrix_norm(A)=}")
    print(f"{torch.linalg.matrix_norm(A, ord=2)=}")

    S = torch.tensor([[2., 1.], [1., 2.]], dtype=torch.float64)
    L, V = torch.linalg.eigh(S)
    print(f"{L=}")
    print(f"{V=}")
    print(f"{V[:, 0]=}")
    print(f"{torch.allclose(S @ V, V * L)=}")

    set_seed(0)
    A = torch.randn(5, 3, dtype=torch.float64)
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    print(f"{U.shape=}")
    print(f"{S.shape=}")
    print(f"{Vh.shape=}")
    print(f"{S=}")
    recon = U @ torch.diag(S) @ Vh
    print(f"{(A - recon).abs().max()=}")


if __name__ == "__main__":
    main()
