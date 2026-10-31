import torch
import torch.nn.functional as F

from common.seed import set_seed


def make_data():
    set_seed(0)
    x0 = torch.randn(100, 2) + torch.tensor([-1.0, -1.0])
    x1 = torch.randn(100, 2) + torch.tensor([1.0, 1.0])
    x = torch.cat((x0, x1))
    y = torch.cat((torch.zeros(100), torch.ones(100)))
    return x, y


def sigmoid(z):
    return 1 / (1 + torch.exp(-z))


def bce(p, y):
    return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()


def naive_log_sigmoid(x):
    return torch.log(sigmoid(x))


def stable_log_sigmoid(x):
    return torch.minimum(x, torch.zeros_like(x)) - torch.log1p(
        torch.exp(-x.abs())
    )


def stable_bce(z, y):
    return -(
        y * stable_log_sigmoid(z) + (1 - y) * stable_log_sigmoid(-z)
    ).mean()


def check_bce(x, y):
    w = torch.tensor([0.5, -0.3])
    b = torch.tensor(0.1)
    z = x @ w + b
    p = sigmoid(z)
    loss = bce(p, y)
    official = F.binary_cross_entropy(p, y)
    print(f"sigmoid(0): {sigmoid(torch.tensor(0.0)).item():.6f}")
    print(f"bce: {loss.item():.6f}  official: {official.item():.6f}")
    torch.testing.assert_close(loss, official)
    print("bce assert_close passed")


def check_log_sigmoid():
    x = torch.tensor([-100.0, 0.0, 100.0])
    print(f"naive log(sigmoid(x)): {naive_log_sigmoid(x)}")
    print(f"log(1 - sigmoid(x)): {torch.log(1 - sigmoid(x))}")
    stable = stable_log_sigmoid(x)
    print(f"stable log(sigmoid(x)): {stable}")
    torch.testing.assert_close(stable, F.logsigmoid(x))
    print("logsigmoid assert_close passed")

    z = torch.tensor([-100.0, 100.0])
    y = torch.tensor([1.0, 0.0])
    naive_loss = bce(sigmoid(z), y)
    stable_loss = stable_bce(z, y)
    print(
        f"extreme bce: {naive_loss.item():.6f}  "
        f"stable bce: {stable_loss.item():.6f}"
    )
    torch.testing.assert_close(
        stable_loss, F.binary_cross_entropy_with_logits(z, y)
    )
    print("bce_with_logits assert_close passed")


def train(x, y, lr=0.5, num_epochs=100, log_every=10):
    w = torch.zeros(2, requires_grad=True)
    b = torch.zeros(1, requires_grad=True)

    for epoch in range(num_epochs):
        z = x @ w + b
        p = sigmoid(z)
        loss = stable_bce(z, y)
        loss.backward()
        with torch.no_grad():
            w -= lr * w.grad
            b -= lr * b.grad
        w.grad.zero_()
        b.grad.zero_()

        if epoch % log_every == 0:
            accuracy = ((p > 0.5).float() == y).float().mean()
            print(
                f"epoch {epoch:3d}  loss {loss.item():.6f}  "
                f"accuracy {accuracy.item():.3f}"
            )

    with torch.no_grad():
        z = x @ w + b
        p = sigmoid(z)
        final_loss = stable_bce(z, y)
        accuracy = ((p > 0.5).float() == y).float().mean()
    print(
        f"final loss: {final_loss.item():.6f}  "
        f"accuracy: {accuracy.item():.3f}"
    )
    print(
        f"final w: [{w[0].item():.6f}, {w[1].item():.6f}], "
        f"b: {b.item():.6f}"
    )
    return w, b


def main():
    x, y = make_data()
    check_bce(x, y)
    print()
    check_log_sigmoid()
    print()
    train(x, y)


if __name__ == "__main__":
    main()
