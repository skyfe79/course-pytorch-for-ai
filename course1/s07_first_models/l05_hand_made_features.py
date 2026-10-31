import matplotlib.pyplot as plt
import torch

from common.seed import set_seed


def make_curved_data():
    set_seed(0)
    X = torch.randn(300, 2, dtype=torch.float32)
    x, y = X[:, 0], X[:, 1]
    labels = (x**2 + 2 * x * y - 0.25 > 0).float()
    return X, labels


def add_features(X):
    x, y = X[:, 0], X[:, 1]
    return torch.stack([x, y, x**2, x * y], dim=1)


def sigmoid(z):
    return 1 / (1 + torch.exp(-z))


def stable_log_sigmoid(x):
    return torch.minimum(x, torch.zeros_like(x)) - torch.log1p(
        torch.exp(-x.abs())
    )


def stable_bce(z, y):
    return -(
        y * stable_log_sigmoid(z) + (1 - y) * stable_log_sigmoid(-z)
    ).mean()


def train(features, labels, lr=0.5, num_epochs=800, log_every=100):
    w = torch.zeros(features.shape[1], requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    for epoch in range(num_epochs):
        z = features @ w + b
        p = sigmoid(z)
        loss = stable_bce(z, labels)
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

        if epoch % log_every == 0:
            accuracy = ((p > 0.5).float() == labels).float().mean()
            print(
                f"epoch {epoch:3d}  loss {loss.item():.6f}  "
                f"accuracy {accuracy.item():.3f}"
            )

    with torch.no_grad():
        z = features @ w + b
        p = sigmoid(z)
        final_loss = stable_bce(z, labels)
        accuracy = ((p > 0.5).float() == labels).float().mean().item()
    print(
        f"final loss: {final_loss.item():.6f}  "
        f"accuracy: {accuracy:.3f}"
    )
    weights = ", ".join(f"{value.item():.6f}" for value in w)
    print(f"final w: [{weights}], b: {b.item():.6f}")
    return w, b, accuracy


def plot_data(X, labels):
    fig, ax = plt.subplots(figsize=(6, 5))
    for label, color in ((0, "tab:blue"), (1, "tab:orange")):
        points = X[labels == label]
        ax.scatter(
            points[:, 0], points[:, 1], color=color, label=f"class {label}"
        )
    ax.set_title("Curved data")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    fig.tight_layout()
    plt.show()


def main():
    X, labels = make_curved_data()
    print(f"class 1 ratio: {labels.mean().item():.3f}")
    print(f"X.shape: {X.shape}")
    print("linear model on (x, y)")
    _, _, linear_accuracy = train(X, labels)
    print()
    features = add_features(X)
    print(f"features.shape: {features.shape}")
    print("linear model on (x, y, x^2, xy)")
    _, _, feature_accuracy = train(features, labels)
    print(
        f"accuracy  (x, y): {linear_accuracy:.3f}  ->  "
        f"(x, y, x^2, xy): {feature_accuracy:.3f}"
    )
    plot_data(X, labels)


if __name__ == "__main__":
    main()
