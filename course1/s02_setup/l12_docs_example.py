import torch
from torch import nn


def check_linear_shape():
    m = nn.Linear(20, 30)
    x = torch.randn(128, 20)
    print(f"{m(x).shape=}")
    x = torch.randn(4, 5, 20)
    print(f"{m(x).shape=}")
    x = torch.randn(128, 10)
    try:
        m(x)
    except RuntimeError as error:
        print(f"{error=}")


def main():
    check_linear_shape()


if __name__ == "__main__":
    main()
