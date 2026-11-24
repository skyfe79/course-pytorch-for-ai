import torch
from torch import nn


def count_parameters(module):
    return sum(p.numel() for p in module.parameters())


def show_parameter_counts():
    layer = nn.Linear(2, 1)
    activation = nn.ReLU()
    loss_fn = nn.MSELoss()
    model = nn.Sequential(nn.Linear(2, 3), nn.ReLU(), nn.Linear(3, 1))
    print(f"{count_parameters(layer)=}")
    print(f"{count_parameters(activation)=}")
    print(f"{count_parameters(loss_fn)=}")
    print(f"{count_parameters(model)=}")

    pred = torch.tensor([1.0, 2.0])
    target = torch.tensor([3.0, 5.0])
    print(f"{loss_fn(pred, target)=}")


def show_shared_base():
    for cls in (nn.Linear, nn.ReLU, nn.MSELoss, nn.Sequential):
        print(f"{cls.__name__=}, {issubclass(cls, nn.Module)=}")


def main():
    show_parameter_counts()
    print()
    show_shared_base()


if __name__ == "__main__":
    main()
