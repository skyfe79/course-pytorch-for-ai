import torch


def gradient_descent():
    x = torch.tensor(0.0, requires_grad=True)
    lr = 0.1

    for step in range(20):
        f = (x - 3) ** 2
        f.backward()
        with torch.no_grad():
            x -= lr * x.grad
        x.grad.zero_()
        print(step, x.item(), f.item())


def descend(lr, steps):
    x = torch.tensor(0.0, requires_grad=True)
    path = []

    for _ in range(steps):
        f = (x - 3) ** 2
        f.backward()
        with torch.no_grad():
            x -= lr * x.grad
        x.grad.zero_()
        path.append(x.item())

    return path


def compare_learning_rates():
    for lr in (0.1, 1.1, 0.001):
        print(lr, descend(lr, 20)[-3:])


def main():
    gradient_descent()
    print()
    compare_learning_rates()


if __name__ == "__main__":
    main()
