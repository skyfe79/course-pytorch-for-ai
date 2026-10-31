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


def main():
    gradient_descent()


if __name__ == "__main__":
    main()
