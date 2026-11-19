import torch
from torch.testing import assert_close

from common.device import get_device
from s03_optimizers.l01_optimizer_interface import SGD


def make_pair(device, dtype):
    w1 = torch.tensor(
        [1.0, -2.0, 3.0], dtype=dtype, device=device, requires_grad=True
    )
    w2 = w1.detach().clone().requires_grad_(True)
    return w1, w2


def check(device, dtype, rtol, atol):
    w1, w2 = make_pair(device, dtype)
    mine = SGD([w1], lr=0.1)
    ref = torch.optim.SGD([w2], lr=0.1)
    for _ in range(3):
        for w, opt in ((w1, mine), (w2, ref)):
            opt.zero_grad()
            (w ** 2).sum().backward()
            opt.step()
        assert_close(w1, w2, rtol=rtol, atol=atol)
    print(f"PASS: device={device}, dtype={dtype}, values={w1.tolist()}")


if __name__ == "__main__":
    check(torch.device("cpu"), torch.float64, rtol=0, atol=0)
    device = get_device()
    check(device, torch.float32, rtol=1e-5, atol=1e-6)
