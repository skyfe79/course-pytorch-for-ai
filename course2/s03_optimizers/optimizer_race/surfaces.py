import torch


A = 1.0
B = 100.0
MINIMUM = (1.0, 1.0)
START_POINT = (-1.5, 2.0)


def rosenbrock(p):
    return (A - p[0]) ** 2 + B * (p[1] - p[0] ** 2) ** 2


if __name__ == "__main__":
    p = torch.tensor(START_POINT, dtype=torch.float64, requires_grad=True)
    loss = rosenbrock(p)
    print(f"f(start)={loss.item():.1f}")
    loss.backward()
    print(f"grad at start={p.grad.tolist()}")
    minimum = torch.tensor(MINIMUM, dtype=torch.float64)
    print(f"f(minimum)={rosenbrock(minimum).item():.1f}")
