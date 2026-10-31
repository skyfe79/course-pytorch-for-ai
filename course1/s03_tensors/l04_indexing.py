import torch

from common.seed import set_seed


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

    set_seed(0)
    x = torch.randn(2, 5)
    print(f"{x=}")

    mask = x > 0
    print(f"{mask=}")
    print(f"{mask.dtype=}")
    print(f"{mask.shape=}")

    print(f"{x[mask]=}")
    print(f"{x[mask].shape=}")
    print(f"{mask.sum()=}")

    middle_mask = (x > -0.5) & (x < 0.5)
    print(f"{middle_mask=}")
    print(f"{x[middle_mask]=}")

    x[mask] = 0.0
    print(f"{x=}")

    x = torch.tensor([[-1.5, 2.0, 0.0], [3.0, -0.5, 1.0]])
    print(f"{x=}")

    y = torch.where(x > 0, x, torch.zeros_like(x))
    print(f"{y=}")

    mask = x > 0
    rows, cols = torch.where(mask)
    print(f"{rows=}")
    print(f"{cols=}")

    print(f"{x[rows, cols]=}")
    print(f"{x[mask]=}")
    print(f"{torch.equal(x[rows, cols], x[mask])=}")


if __name__ == "__main__":
    main()
