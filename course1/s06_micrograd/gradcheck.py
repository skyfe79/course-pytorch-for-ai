import math

from s06_micrograd.value import Value


def numeric(f, x, h=1e-6):
    return (f(x + h) - f(x - h)) / (2 * h)


def analytic(op, x):
    v = Value(x)
    out = op(v)
    out.grad = 1.0
    out._backward()
    return v.grad


def main():
    cases = {
        "+3": (lambda v: v + 3, lambda x: x + 3, 2.0),
        "*3": (lambda v: v * 3, lambda x: x * 3, 2.0),
        "**3": (lambda v: v ** 3, lambda x: x ** 3, 2.0),
        "tanh": (lambda v: v.tanh(), math.tanh, 0.5),
        "exp": (lambda v: v.exp(), math.exp, 1.0),
    }
    for name, (op, f, x) in cases.items():
        a = analytic(op, x)
        n = numeric(f, x)
        print(f"{name} {a} {n} {abs(a - n) < 1e-5}")


if __name__ == "__main__":
    main()
