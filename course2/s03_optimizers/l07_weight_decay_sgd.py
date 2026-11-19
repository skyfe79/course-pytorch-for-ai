import torch
from torch.testing import assert_close


def sgd_l2(p, g, lr, wd):
    g = g + wd * p
    return p - lr * g


def sgd_decoupled(p, g, lr, wd):
    p = p * (1 - lr * wd)
    return p - lr * g


if __name__ == "__main__":
    def rounded(tensor):
        return [round(value, 6) for value in tensor.tolist()]

    lr, wd = 0.1, 0.1
    initial = torch.tensor([1.0, -2.0], device="cpu", dtype=torch.float64)
    l2 = initial.clone().requires_grad_(True)
    decoupled = initial.clone().requires_grad_(True)
    reference = initial.clone().requires_grad_(True)
    opt = torch.optim.SGD([reference], lr=lr, weight_decay=wd, momentum=0)

    print("p - lr*(g + wd*p) = p*(1 - lr*wd) - lr*g")
    print(f"device={initial.device}, dtype={initial.dtype}, lr={lr}, wd={wd}")
    print("step | L2 | decoupled")
    for step in range(1, 6):
        l2_grad, = torch.autograd.grad((l2 ** 2).sum(), l2)
        decoupled_grad, = torch.autograd.grad(
            (decoupled ** 2).sum(), decoupled
        )
        l2 = sgd_l2(l2, l2_grad, lr, wd).detach().requires_grad_(True)
        decoupled = sgd_decoupled(
            decoupled, decoupled_grad, lr, wd
        ).detach().requires_grad_(True)

        opt.zero_grad()
        (reference ** 2).sum().backward()
        opt.step()
        assert_close(l2, decoupled)
        assert_close(l2, reference)
        print(f"{step:4d} | {rounded(l2)} | {rounded(decoupled)}")

    print("PASS: SGD L2 == decoupled decay, steps=5")
    print("PASS: custom SGD == torch.optim.SGD, momentum=0")
