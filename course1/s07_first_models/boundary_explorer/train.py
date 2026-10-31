import torch

from s07_first_models.boundary_explorer.datasets import make_moons
from s07_first_models.boundary_explorer.models import LinearRegression


def mse(pred, target):
    return ((pred - target) ** 2).mean()


def fit(model, X, target, loss_fn, lr, epochs, log_every=500):
    losses = []

    for epoch in range(1, epochs + 1):
        pred = model.forward(X)
        loss = loss_fn(pred, target)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters:
                p -= lr * p.grad
        for p in model.parameters:
            p.grad.zero_()

        losses.append(loss.item())
        if log_every and (epoch == 1 or epoch % log_every == 0):
            print(f"epoch {epoch:4d}  loss {losses[-1]:.6f}")

    return losses


def accuracy(model, X, y):
    with torch.no_grad():
        pred = model.predict_class(X)
        return (pred == y).float().mean().item()


def main():
    seed = 0
    lr = 0.1
    epochs = 2000
    X, y = make_moons(300, seed)
    print(f"linear  seed {seed}  lr {lr}  epochs {epochs}")
    model = LinearRegression(X.shape[1], 2, seed)
    fit(model, X, model.target(y), mse, lr, epochs)

    with torch.no_grad():
        out = model.forward(X).squeeze(1)
    print(f"raw prediction min: {out.min().item():.6f}")
    print(f"raw prediction max: {out.max().item():.6f}")
    print(f"threshold accuracy (pred > 0.5): {accuracy(model, X, y):.3f}")


if __name__ == "__main__":
    main()
