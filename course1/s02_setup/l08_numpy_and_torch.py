import numpy as np
import torch


def same_calculation():
    a = np.array([1.0, 2.0, 3.0])
    t = torch.tensor([1.0, 2.0, 3.0])
    print(f"{a * 2=}")
    print(f"{t * 2=}")
    print(f"{a * 2 + 1=}")
    print(f"{t * 2 + 1=}")


def main():
    same_calculation()


if __name__ == "__main__":
    main()
