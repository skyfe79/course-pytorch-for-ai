import torch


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


if __name__ == "__main__":
    main()
