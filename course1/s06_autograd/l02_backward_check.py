import torch


def backward_fills_grad():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x ** 2).sum()
    print(f"{x.grad=}")
    y.backward()
    print(f"{x.grad=}")


def compare_derivatives():
    def f(x):
        return x ** 3 + torch.sin(x)

    x = torch.tensor(1.5, dtype=torch.float64, device="cpu", requires_grad=True)
    y = f(x)
    y.backward()
    auto = x.grad

    x0 = x.detach()
    hand = 3 * x0 ** 2 + torch.cos(x0)
    h = 1e-6
    fd = (f(x0 + h) - f(x0 - h)) / (2 * h)

    print(f"{auto=}")
    print(f"{hand=}")
    print(f"{fd=}")
    print(f"{auto.item()=:.15f}")
    print(f"{hand.item()=:.15f}")
    print(f"{fd.item()=:.15f}")
    return auto, hand, fd


def check_close(auto, hand, fd):
    print(f"{(auto == fd)=}")
    print(f"{torch.allclose(auto, hand)=}")
    torch.testing.assert_close(auto, hand)
    print("assert_close(auto, hand) passed")
    torch.testing.assert_close(auto, fd, rtol=1e-5, atol=1e-8)
    print("assert_close(auto, fd) passed")

    try:
        torch.testing.assert_close(auto, hand + 1e-3)
    except AssertionError as e:
        print(e)


def main():
    backward_fills_grad()
    print()
    auto, hand, fd = compare_derivatives()
    print()
    check_close(auto, hand, fd)


if __name__ == "__main__":
    main()
