import torch

from common.seed import set_seed


def main():
    set_seed(0)
    x = torch.randn(3, 4)
    print(f"{x.shape=}")
    print(f"{x.dtype=}")
    print(f"{x.device=}")


if __name__ == "__main__":
    main()
