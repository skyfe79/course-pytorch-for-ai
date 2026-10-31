import torch

from common.device import get_device


def main():
    device = get_device()
    x = torch.tensor([1.0, 2.0, 2.0, 3.0, 2.0], device=device)
    try:
        result = torch.mode(x)
    except NotImplementedError as e:
        print(e)
    else:
        print(f"{result.values=}")
        print(f"{result.values.device=}")


if __name__ == "__main__":
    main()
