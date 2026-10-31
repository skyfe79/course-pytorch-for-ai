from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.seed import set_seed


def make_data():
    set_seed(0)
    x = torch.randn(100)
    y = 2 * x + 1 + 0.1 * torch.randn(100)
    return x, y


def train(x, y, lr, num_epochs, log_every=10):
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)
    losses = []

    for epoch in range(num_epochs):
        pred = w * x + b
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

        losses.append(loss.item())
        if epoch % log_every == 0:
            print(f"epoch {epoch:3d}  loss {losses[-1]:.6f}")

    return losses


def main():
    x, y = make_data()
    lr = 0.1
    large_lr = 0.95

    print(f"lr = {lr}")
    losses = train(x, y, lr=lr, num_epochs=100)
    print(f"first loss: {losses[0]:.6f}")
    print(f"last loss: {losses[-1]:.6f}")

    print(f"lr = {large_lr}")
    large_losses = train(x, y, lr=large_lr, num_epochs=100)
    print(f"first loss: {large_losses[0]:.6f}")
    print(f"last loss: {large_losses[-1]:.6f}")

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, history, rate in zip(axes, (losses, large_losses), (lr, large_lr)):
        ax.plot(range(len(history)), history)
        ax.set_title(f"lr = {rate}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("loss")
    fig.tight_layout()

    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/l02_loss_curve.png")
    print("saved outputs/l02_loss_curve.png")
    plt.show()


if __name__ == "__main__":
    main()
