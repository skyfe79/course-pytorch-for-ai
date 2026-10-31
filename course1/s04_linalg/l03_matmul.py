import torch

from common.seed import set_seed


def main():
    A = torch.arange(6.).reshape(2, 3)
    B = torch.arange(12.).reshape(3, 4)
    print(f"{(A @ B).shape=}")
    print(f"{torch.allclose(A @ B, torch.matmul(A, B))=}")

    print(f"{A * A=}")
    print(f"{(A * A).shape=}")

    try:
        A @ A
    except RuntimeError as error:
        print(f"{error}")

    v = torch.tensor([1., 2., 3.])
    print(f"{v @ v=}")

    set_seed(0)
    a = torch.randn(5, 2, 3)
    b = torch.randn(3, 4)
    print(f"{(a @ b).shape=}")

    c = torch.randn(5, 3, 4)
    print(f"{(a @ c).shape=}")

    loop = torch.stack([a[i] @ c[i] for i in range(5)])
    print(f"{torch.allclose(a @ c, loop, atol=1e-6)=}")


if __name__ == "__main__":
    main()
