import torch


def leaf_tensors():
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    w = torch.tensor([1.0, 4.0], requires_grad=True)
    print(f"{x.requires_grad=}")
    print(f"{x.is_leaf=}")

    y = (x * w).sum()
    print(f"{y=}")
    print(f"{y.requires_grad=}")
    print(f"{y.is_leaf=}")

    c = torch.tensor([1.0, 2.0])
    print(f"{c.requires_grad=}")
    print(f"{c.is_leaf=}")
    print(f"{(c * w).requires_grad=}")
    print(f"{(c * 2).requires_grad=}")


def main():
    leaf_tensors()


if __name__ == "__main__":
    main()
