import copy

import torch
from torch import nn

from common.seed import set_seed


def make_model():
    return nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))


def make_data():
    generator = torch.Generator().manual_seed(17)
    x = torch.rand(128, 1, generator=generator) * 4 - 2
    noise = torch.randn(128, 1, generator=generator) * 0.08
    y = torch.sin(2 * x) + 0.3 * x + noise
    return x, y


def train_by_hand(model, x, y, lr, epochs):
    loss_fn = nn.MSELoss()
    losses = []
    model.train()
    model.zero_grad()
    for _ in range(epochs):
        loss = loss_fn(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= lr * p.grad
                p.grad.zero_()
        losses.append(loss.item())
    return losses


def train_with_sgd(model, x, y, lr, epochs):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses = []
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def compare_loops():
    x, y = make_data()
    model = make_model()
    sgd_model = copy.deepcopy(model)
    epochs = 80
    hand_losses = train_by_hand(model, x, y, lr=0.1, epochs=epochs)
    sgd_losses = train_with_sgd(sgd_model, x, y, lr=0.1, epochs=epochs)

    print(f"{'epoch':>5}  {'by hand':>10}  {'SGD':>10}")
    for index in range(9, epochs, 10):
        print(
            f"{index + 1:5d}  {hand_losses[index]:10.6f}  "
            f"{sgd_losses[index]:10.6f}"
        )
    hand_tensor = torch.tensor(hand_losses)
    sgd_tensor = torch.tensor(sgd_losses)
    max_difference = (hand_tensor - sgd_tensor).abs().max().item()
    print(
        f"allclose={torch.allclose(hand_tensor, sgd_tensor)}  "
        f"max abs difference={max_difference:.3e}"
    )


def main():
    set_seed(0)
    compare_loops()


if __name__ == "__main__":
    main()
