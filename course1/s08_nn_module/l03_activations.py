import torch
from torch import nn

from common.seed import set_seed


def fold_two_linears(x):
    two = nn.Sequential(nn.Linear(3, 4), nn.Linear(4, 2))
    W1, b1 = two[0].weight, two[0].bias
    W2, b2 = two[1].weight, two[1].bias
    one = nn.Linear(3, 2)
    with torch.no_grad():
        one.weight.copy_(W2 @ W1)
        one.bias.copy_(W2 @ b1 + b2)
    print(f"{one.weight.shape=}")
    print(f"{sum(p.numel() for p in two.parameters())=}")
    print(f"{sum(p.numel() for p in one.parameters())=}")
    print(f"{torch.allclose(two(x), one(x), atol=1e-6)=}")
    return two, one


def main():
    set_seed(0)
    x = torch.randn(5, 3)
    two, one = fold_two_linears(x)


if __name__ == "__main__":
    main()
