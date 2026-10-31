import torch


def main():
    v = torch.tensor([3., 4.])
    print(f"{torch.linalg.norm(v)=}")
    print(f"{torch.linalg.vector_norm(v, ord=1)=}")
    print(f"{torch.linalg.vector_norm(v, ord=float('inf'))=}")

    A = torch.tensor([[1., 2.], [3., 4.]])
    print(f"{torch.linalg.matrix_norm(A)=}")
    print(f"{torch.linalg.matrix_norm(A, ord=2)=}")


if __name__ == "__main__":
    main()
