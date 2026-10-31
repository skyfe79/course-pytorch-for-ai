import torch

from common.seed import set_seed


def make_data():
    set_seed(0)
    x = torch.randn(100)
    y = 2 * x + 1 + 0.1 * torch.randn(100)
    return x, y


def train(x, y, lr=0.1, steps=200):
    w = torch.zeros(1, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    for step in range(steps):
        pred = w * x + b
        loss = ((pred - y) ** 2).mean()
        loss.backward()
        if step == 0:
            print(f"initial loss: {loss.item():.6f}")
            print(f"initial w.grad: {w.grad.item():.6f}")
            print(f"initial b.grad: {b.grad.item():.6f}")
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

    with torch.no_grad():
        final_loss = ((w * x + b - y) ** 2).mean()
    print(f"final loss: {final_loss.item():.6f}")
    print(f"final w: {w.item():.6f}, b: {b.item():.6f}")
    return w, b


def main():
    x, y = make_data()
    train(x, y)


if __name__ == "__main__":
    main()
