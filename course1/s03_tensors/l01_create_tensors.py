import torch

from common.seed import set_seed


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

    evens = torch.arange(0, 10, 2)
    steps = torch.linspace(0, 1, 5)
    print(f"{evens=}")
    print(f"{evens.shape=}")
    print(f"{steps=}")
    print(f"{steps.shape=}")

    set_seed(0)
    uniform = torch.rand(2, 3)
    normal = torch.randn(2, 3)
    ints = torch.randint(0, 10, (2, 3))
    print(f"{uniform=}")
    print(f"{uniform.shape=}")
    print(f"{normal=}")
    print(f"{normal.shape=}")
    print(f"{ints=}")
    print(f"{ints.shape=}")

    zeros_like_c = torch.zeros_like(c)
    ones_like_c = torch.ones_like(c)
    print(f"{zeros_like_c=}")
    print(f"{zeros_like_c.shape=}")
    print(f"{ones_like_c=}")
    print(f"{ones_like_c.shape=}")


if __name__ == "__main__":
    main()
