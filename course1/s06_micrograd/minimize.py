from s06_micrograd.value import Value
from s06_autograd.l06_descent_path import descend2d


def minimize(lr, steps):
    x = Value(-4.0)
    y = Value(3.0)
    print(f"{'step':>4}  {'f':>12}  {'x':>12}  {'y':>12}")

    for step in range(1, steps + 1):
        f = x ** 2 + 3 * y ** 2
        f.backward()
        x.data -= lr * x.grad
        y.data -= lr * y.grad

        if step % 5 == 0 or step == steps:
            f_value = x.data ** 2 + 3 * y.data ** 2
            print(
                f"{step:4d}  {f_value:12.6f}  "
                f"{x.data:12.6f}  {y.data:12.6f}"
            )

    return x.data, y.data


def main():
    lr = 0.1
    steps = 30
    x, y = minimize(lr, steps)
    path = descend2d(lr, steps)
    print(f"micrograd ({x:.6f}, {y:.6f})")
    print(f"torch     ({path[-1, 0].item():.6f}, {path[-1, 1].item():.6f})")


if __name__ == "__main__":
    main()
