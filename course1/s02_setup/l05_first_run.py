import random

import numpy as np
import torch

from common.device import get_device
from common.seed import set_seed


def main():
    print("Running from the s02_setup package.")
    set_seed(0)
    print(f"Python random: {random.random()}")
    print(f"NumPy random: {np.random.rand()}")
    print(f"PyTorch random: {torch.rand(1).item()}")
    get_device()


if __name__ == "__main__":
    main()
