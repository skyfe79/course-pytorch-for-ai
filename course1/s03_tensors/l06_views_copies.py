import numpy as np
import torch

from common.device import get_device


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

    arr = np.zeros(3)
    t = torch.from_numpy(arr)

    arr[0] = 5
    print(f"{t=}")
    print(f"{t.dtype=}")

    back = t.numpy()
    t[1] = 7
    print(f"{arr=}")
    print(f"{back=}")

    s = t.sum().item()
    print(f"{s=}")
    print(f"{type(s)=}")

    values = t.tolist()
    print(f"{values=}")
    print(f"{type(values)=}")

    t[2] = 9
    print(f"{values=}")

    device = get_device()
    g = torch.ones(3).to(device)
    try:
        print(f"{g.numpy()=}")
    except TypeError as error:
        print(f"{error}")

    print(f"{g.cpu().numpy()=}")


if __name__ == "__main__":
    main()
