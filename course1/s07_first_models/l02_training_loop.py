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
    losses = train(x, y, lr=0.1, num_epochs=100)
    print(f"first loss: {losses[0]:.6f}")
    print(f"last loss: {losses[-1]:.6f}")


if __name__ == "__main__":
    main()
