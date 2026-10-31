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


def zero_and_no_grad(x):
    x.grad.zero_()
    y = (x ** 2).sum()
    y.backward()
    print(f"{x.grad=}")

    with torch.no_grad():
        z = x * 2
        print(f"{z.requires_grad=}")
        x -= 0.1 * x.grad
    print(f"{x=}, {x.requires_grad=}, {x.is_leaf=}")


def detach_to_numpy():
    x = torch.tensor([1.0, 2.0], requires_grad=True)
    try:
        x.numpy()
    except RuntimeError as e:
        print(e)

    a = x.detach().cpu().numpy()
    print(f"{a=}")
    x_detached = x.detach()
    print(f"{x_detached.requires_grad=}")
    a[0] = 10.0
    print(f"{x=}")


def main():
    x = grad_accumulates()
    print()
    zero_and_no_grad(x)
    print()
    detach_to_numpy()


if __name__ == "__main__":
    main()
