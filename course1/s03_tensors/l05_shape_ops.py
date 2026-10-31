import torch

from common.seed import set_seed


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

    set_seed(0)
    x = torch.randn(2, 3, 4)

    p = x.permute(2, 0, 1)
    print(f"{p.shape=}")
    print(f"{p.is_contiguous()=}")

    print(f"{x.unsqueeze(0).shape=}")
    print(f"{x.unsqueeze(-1).shape=}")

    y = torch.zeros(1, 3, 1)
    print(f"{y.squeeze().shape=}")
    print(f"{y.squeeze(0).shape=}")

    z = torch.zeros(1, 1, 4)
    print(f"{z.squeeze().shape=}")
    print(f"{z.squeeze(1).shape=}")

    print(f"{x.flatten(start_dim=1).shape=}")

    a = torch.zeros(2, 3)
    b = torch.ones(2, 3)

    print(f"{torch.cat([a, b], dim=0).shape=}")
    print(f"{torch.cat([a, b], dim=1).shape=}")
    print(f"{torch.stack([a, b], dim=0).shape=}")
    print(f"{torch.stack([a, b], dim=0)=}")

    c = torch.zeros(2, 4)
    try:
        print(f"{torch.cat([a, c], dim=0)=}")
    except RuntimeError as error:
        print(f"{error}")

    try:
        print(f"{torch.stack([a, c])=}")
    except RuntimeError as error:
        print(f"{error}")

    print(f"{torch.cat([a, b], dim=0).data_ptr() == a.data_ptr()=}")


if __name__ == "__main__":
    main()
