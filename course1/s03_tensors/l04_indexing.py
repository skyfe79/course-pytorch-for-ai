import torch


def main():
    x = torch.arange(12).reshape(3, 4)
    print(f"{x=}")

    print(f"{x[0]=}")
    print(f"{x[0].shape=}")

    print(f"{x[-1]=}")
    print(f"{x[-1].shape=}")

    print(f"{x[:, 1]=}")
    print(f"{x[:, 1].shape=}")

    print(f"{x[:, -1]=}")
    print(f"{x[:, -1].shape=}")

    print(f"{x[::2]=}")
    print(f"{x[::2].shape=}")

    print(f"{x[:, ::2]=}")
    print(f"{x[:, ::2].shape=}")

    try:
        print(f"{x[::-1]=}")
    except ValueError as e:
        print(f"{e}")

    print(f"{torch.flip(x, dims=[0])=}")

    idx = torch.tensor([2, 0])
    print(f"{x[idx]=}")
    print(f"{x[idx].shape=}")

    repeat_idx = torch.tensor([1, 1, 0])
    print(f"{x[repeat_idx]=}")
    print(f"{x[repeat_idx].shape=}")

    print(f"{x[0:2].data_ptr() == x.data_ptr()=}")
    print(f"{x[idx].data_ptr() == x.data_ptr()=}")


if __name__ == "__main__":
    main()
