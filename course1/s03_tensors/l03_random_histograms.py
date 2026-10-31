from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.seed import set_seed


def main():
    set_seed(0)
    u = torch.rand(10_000)
    n = torch.randn(10_000)

    print(f"{u.mean()=}")
    print(f"{u.std()=}")
    print(f"{n.mean()=}")
    print(f"{n.std()=}")

    fig, axes = plt.subplots(1, 2)
    axes[0].hist(u.numpy(), bins=50)
    axes[0].set_title("torch.rand")
    axes[1].hist(n.numpy(), bins=50)
    axes[1].set_title("torch.randn")

    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/l03_random_histograms.png")
    plt.show()


if __name__ == "__main__":
    main()
