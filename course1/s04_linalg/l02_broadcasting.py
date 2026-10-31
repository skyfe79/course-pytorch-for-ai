import torch


def main():
    m = torch.arange(12.).reshape(3, 4)
    row = torch.tensor([10., 20., 30., 40.])
    print(f"{m + row=}")
    print(f"{(m + row).shape=}")

    col = torch.tensor([100., 200., 300.])
    try:
        print(f"{m + col=}")
    except RuntimeError as error:
        print(f"{error}")

    print(f"{m + col.reshape(3, 1)=}")
    print(f"{(m + col.reshape(3, 1)).shape=}")

    print(f"{col[:, None].shape=}")
    print(f"{torch.equal(m + col.reshape(3, 1), m + col[:, None])=}")
    print(f"{row.expand(3, 4).stride()=}")

    y = torch.tensor([1., 2., 3.])
    pred = torch.tensor([[1.], [2.], [3.]])
    diff = pred - y
    print(f"{diff.shape=}")
    print(f"{diff=}")
    print(f"{(diff ** 2).mean()=}")

    y2 = y.reshape(-1, 1)
    assert pred.shape == y2.shape
    print(f"{((pred - y2) ** 2).mean()=}")


if __name__ == "__main__":
    main()
