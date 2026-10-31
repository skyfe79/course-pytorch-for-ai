import torch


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


if __name__ == "__main__":
    main()
