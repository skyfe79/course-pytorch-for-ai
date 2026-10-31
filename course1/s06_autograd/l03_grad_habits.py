import torch


def grad_accumulates():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    y = (x ** 2).sum()
    y.backward()
    print(f"{x.grad=}")

    y = (x ** 2).sum()
    y.backward()
    print(f"{x.grad=}")

    expected = 2 * x.detach()
    try:
        torch.testing.assert_close(x.grad, expected)
    except AssertionError as e:
        print(e)
    return x


def main():
    grad_accumulates()


if __name__ == "__main__":
    main()
