import torch
from torch.utils.data import DataLoader, TensorDataset

from common.seed import set_seed


def main():
    set_seed(0)
    x = torch.linspace(-1, 1, 100).reshape(-1, 1)
    y = 2 * x + 1 + 0.1 * torch.randn_like(x)
    loader = DataLoader(TensorDataset(x, y), batch_size=20, shuffle=True)
    print(f"{x.shape=}")
    print(f"{y.shape=}")
    print(f"{len(loader)=}")


if __name__ == "__main__":
    main()
