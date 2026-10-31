import torch
from torch import nn

from common.seed import set_seed
from s08_nn_module.l01_module_and_parameter import TinyLinear


def compare_with_linear(x):
    hand = TinyLinear()
    lin = nn.Linear(2, 1)
    print(f"{hand.w.shape=}")
    print(f"{lin.weight.shape=}")
    print(f"{lin.bias.shape=}")
    before_copy = torch.allclose(hand(x), lin(x))
    print(f"{before_copy=}")
    with torch.no_grad():
        lin.weight.copy_(hand.w.T)
        lin.bias.copy_(hand.b)
    after_copy = torch.allclose(hand(x), lin(x))
    print(f"{after_copy=}")


def main():
    set_seed(0)
    x = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
    compare_with_linear(x)


if __name__ == "__main__":
    main()
