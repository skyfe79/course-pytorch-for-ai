import torch


def backward_fills_grad():
    x = torch.tensor([1.0, 2.0, 3.0], requires_grad=True)
    y = (x ** 2).sum()
    print(f"{x.grad=}")
    y.backward()
    print(f"{x.grad=}")


def main():
    backward_fills_grad()


if __name__ == "__main__":
    main()
