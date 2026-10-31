import torch


def main():
    x = torch.arange(12)
    print(f"{x=}")

    a = x.view(3, 4)
    print(f"{a=}")
    print(f"{a.shape=}")
    print(f"{a.stride()=}")
    print(f"{a.is_contiguous()=}")
    print(f"{a.data_ptr() == x.data_ptr()=}")

    print(f"{x.view(-1, 6).shape=}")

    b = a.t()
    print(f"{b.shape=}")
    print(f"{b.is_contiguous()=}")
    print(f"{b.stride()=}")

    try:
        print(f"{b.view(12)=}")
    except RuntimeError as error:
        print(f"{error}")

    c = b.contiguous().view(12)
    print(f"{c=}")
    print(f"{c.data_ptr() == b.data_ptr()=}")

    d = b.reshape(12)
    print(f"{d=}")
    print(f"{d.data_ptr() == b.data_ptr()=}")

    e = a.reshape(12)
    print(f"{e.data_ptr() == a.data_ptr()=}")


if __name__ == "__main__":
    main()
