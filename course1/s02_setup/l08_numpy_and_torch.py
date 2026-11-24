import numpy as np
import torch

from common.device import get_device


def same_calculation():
    a = np.array([1.0, 2.0, 3.0])
    t = torch.tensor([1.0, 2.0, 3.0])
    print(f"{a * 2=}")
    print(f"{t * 2=}")
    print(f"{a * 2 + 1=}")
    print(f"{t * 2 + 1=}")


def calculate_on_device():
    device = get_device()
    t = torch.tensor([1.0, 2.0, 3.0])
    moved = t.to(device)
    print(f"{t.device=}")
    print(f"{moved.device=}")
    print(f"{moved * 2 + 1=}")


def record_and_differentiate():
    x = torch.tensor(3.0, requires_grad=True)
    y = x ** 2
    print(f"{y=}")
    print(f"{x.grad=}")
    y.backward()
    print(f"{x.grad=}")
    print(f"{2 * x.item()=}")


def main():
    same_calculation()
    print()
    calculate_on_device()
    print()
    record_and_differentiate()


if __name__ == "__main__":
    main()
