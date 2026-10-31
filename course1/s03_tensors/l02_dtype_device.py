import torch


def main():
    a = torch.tensor([1., 2., 3.])
    print(f"{a=}")
    print(f"{a.dtype=}")

    b = torch.tensor([1, 2, 3])
    print(f"{b=}")
    print(f"{b.dtype=}")

    mask = a > 1
    print(f"{mask=}")
    print(f"{mask.dtype=}")

    b_float = b.float()
    print(f"{b_float=}")
    print(f"{b_float.dtype=}")

    b_to = b.to(torch.float32)
    print(f"{b_to=}")
    print(f"{b_to.dtype=}")


if __name__ == "__main__":
    main()
