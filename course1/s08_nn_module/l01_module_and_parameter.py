import torch
from torch import nn

from common.seed import set_seed


class TinyLinear(nn.Module):
    def __init__(self):
        super().__init__()
        self.w = nn.Parameter(torch.randn(2, 1))
        self.b = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return x @ self.w + self.b


class NoSuperInit(nn.Module):
    def __init__(self):
        self.w = nn.Parameter(torch.randn(2, 1))


def show_init_error():
    try:
        NoSuperInit()
    except AttributeError as e:
        print(e)


def main():
    set_seed(0)
    model = TinyLinear()
    print(model)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    output = model(x)
    print(f"{output.shape=}")
    show_init_error()


if __name__ == "__main__":
    main()
