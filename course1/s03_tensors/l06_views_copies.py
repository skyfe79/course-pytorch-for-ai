import torch


def main():
    x = torch.zeros(4)
    v = x.view(2, 2)
    c = x.clone()

    v.add_(1)
    print(f"{x=}")
    print(f"{c=}")

    print(f"{x.data_ptr() == v.data_ptr()=}")
    print(f"{x.data_ptr() == c.data_ptr()=}")

    y = x.add(1)
    print(f"{y=}")
    print(f"{x=}")

    x.add_(1)
    print(f"{x=}")


if __name__ == "__main__":
    main()
