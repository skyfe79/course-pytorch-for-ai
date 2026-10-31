import torch


def main():
    a = torch.tensor(3.0)
    b = torch.tensor([1., 2., 3.])
    c = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    print(f"{a=}")
    print(f"{a.shape=}")
    print(f"{b=}")
    print(f"{b.shape=}")
    print(f"{c=}")
    print(f"{c.shape=}")

    zeros = torch.zeros(2, 3)
    ones = torch.ones(2, 3)
    sevens = torch.full((2, 3), 7.0)
    print(f"{zeros=}")
    print(f"{zeros.shape=}")
    print(f"{ones=}")
    print(f"{ones.shape=}")
    print(f"{sevens=}")
    print(f"{sevens.shape=}")


if __name__ == "__main__":
    main()
