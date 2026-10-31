import torch

from s06_micrograd.value import Value


def compare_neuron():
    x, w, b = Value(0.5), Value(-1.5), Value(0.8)
    xt = torch.tensor(0.5, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(-1.5, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(0.8, dtype=torch.float64, requires_grad=True)

    y = ((x * w + b).tanh()) ** 2
    yt = torch.tanh(xt * wt + bt) ** 2
    y.backward()
    yt.backward()

    torch.testing.assert_close(y.data, yt.item())
    torch.testing.assert_close(x.grad, xt.grad.item())
    torch.testing.assert_close(w.grad, wt.grad.item())
    torch.testing.assert_close(b.grad, bt.grad.item())
    print(
        f"neuron ok  y={y.data:.6f}  "
        f"grads=[{x.grad:.6f}, {w.grad:.6f}, {b.grad:.6f}]"
    )


def compare_exp_powers():
    a, b = Value(0.3), Value(-1.2)
    at = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(-1.2, dtype=torch.float64, requires_grad=True)

    y = (a * b).exp() + a ** 3 + b * 2
    yt = torch.exp(at * bt) + at ** 3 + bt * 2
    y.backward()
    yt.backward()

    torch.testing.assert_close(y.data, yt.item())
    torch.testing.assert_close(a.grad, at.grad.item())
    torch.testing.assert_close(b.grad, bt.grad.item())
    print(
        f"exp powers ok  y={y.data:.6f}  "
        f"grads=[{a.grad:.6f}, {b.grad:.6f}]"
    )


def compare_shared_middle():
    x, y = Value(1.5), Value(-0.4)
    xt = torch.tensor(1.5, dtype=torch.float64, requires_grad=True)
    yt = torch.tensor(-0.4, dtype=torch.float64, requires_grad=True)

    z = x * y
    zt = xt * yt
    out = z * z + z.tanh() + 1
    out_t = zt * zt + torch.tanh(zt) + 1
    out.backward()
    out_t.backward()

    torch.testing.assert_close(out.data, out_t.item())
    torch.testing.assert_close(x.grad, xt.grad.item())
    torch.testing.assert_close(y.grad, yt.grad.item())
    print(
        f"shared middle ok  y={out.data:.6f}  "
        f"grads=[{x.grad:.6f}, {y.grad:.6f}]"
    )


def main():
    compare_neuron()
    compare_exp_powers()
    compare_shared_middle()
    print("all close")


if __name__ == "__main__":
    main()
