import torch
from torch import nn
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

    model = nn.Linear(1, 1)
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    print(f"before: {model.weight.item()=:.4f}")
    print(f"before: {model.bias.item()=:.4f}")
    full_loss = loss_fn(model(x), y).item()
    print(f"before: {full_loss=:.4f}")


if __name__ == "__main__":
    main()
