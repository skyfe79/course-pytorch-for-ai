import torch
from torch import nn
from torch.utils.data import TensorDataset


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


def check_dataset_sizes():
    x = torch.randn(100, 1)
    y = torch.randn(100)
    print(f"{x.shape=}")
    print(f"{y.shape=}")
    dataset = TensorDataset(x, y)
    print(f"{len(dataset)=}")
    try:
        TensorDataset(x, y[:99])
    except AssertionError as error:
        print(f"{error=}")


def main():
    check_linear_shape()
    print()
    check_dataset_sizes()


if __name__ == "__main__":
    main()
