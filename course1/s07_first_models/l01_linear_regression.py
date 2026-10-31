import math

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


def compare_nll(x, y, w, b):
    const = 0.5 * math.log(2 * math.pi)
    print(f"const: {const:.6f}")
    print(
        f"{'w0':>10} {'b0':>10} {'mse':>10} {'nll':>10} "
        f"{'nll - 0.5 * mse':>16}"
    )
    for w0, b0 in ((0.0, 0.0), (1.0, 0.5), (2.0, 1.0), (w, b)):
        pred = w0 * x + b0
        mse = ((pred - y) ** 2).mean()
        nll = -torch.distributions.Normal(pred, 1.0).log_prob(y).mean()
        difference = nll - 0.5 * mse
        print(
            f"{w0:10.6f} {b0:10.6f} {mse.item():10.6f} "
            f"{nll.item():10.6f} {difference.item():16.6f}"
        )


def main():
    x, y = make_data()
    w, b = train(x, y)
    print()
    compare_nll(x, y, w.item(), b.item())


if __name__ == "__main__":
    main()
