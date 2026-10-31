import torch


def leaf_tensors():
    x = torch.tensor([2.0, 3.0], requires_grad=True)
    w = torch.tensor([1.0, 4.0], requires_grad=True)
    print(f"{x.requires_grad=}")
    print(f"{x.is_leaf=}")

    y = (x * w).sum()
    print(f"{y=}")
    print(f"{y.requires_grad=}")
    print(f"{y.is_leaf=}")

    c = torch.tensor([1.0, 2.0])
    print(f"{c.requires_grad=}")
    print(f"{c.is_leaf=}")
    print(f"{(c * w).requires_grad=}")
    print(f"{(c * 2).requires_grad=}")


def show_graph(fn, depth=0):
    indent = "  " * depth
    if fn is None:
        print(f"{indent}None")
        return

    name = type(fn).__name__
    if hasattr(fn, "variable"):
        print(f"{indent}{name} -> {fn.variable!r}")
    else:
        print(f"{indent}{name}")

    for next_fn, _ in fn.next_functions:
        show_graph(next_fn, depth + 1)


def follow_grad_fn():
    x = torch.tensor(2.0, requires_grad=True)
    w = torch.tensor(3.0, requires_grad=True)
    y = x * w
    z = y + 1
    print(f"{z.grad_fn=}")
    print(f"{z.grad_fn.next_functions=}")
    print(f"{y.grad_fn.next_functions=}")
    show_graph(z.grad_fn)

    q = z ** 2
    print(f"{q.grad_fn=}")
    show_graph(q.grad_fn)
    print(f"{x.grad=}")


def main():
    leaf_tensors()
    print()
    follow_grad_fn()


if __name__ == "__main__":
    main()
