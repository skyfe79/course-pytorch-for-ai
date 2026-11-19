import torch
from torch.optim import Optimizer
from torch.testing import assert_close


class MomentumSGD(Optimizer):
    def __init__(self, params, lr=0.01, momentum=0.9):
        super().__init__(params, dict(lr=lr, momentum=momentum))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    buf = state["momentum_buffer"] = p.grad.detach().clone()
                else:
                    buf = state["momentum_buffer"]
                    buf.mul_(group["momentum"]).add_(p.grad)
                p.add_(buf, alpha=-group["lr"])


if __name__ == "__main__":
    w1 = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    mine = MomentumSGD([w1], lr=0.1, momentum=0.9)
    ref = torch.optim.SGD([w2], lr=0.1, momentum=0.9)

    for step in range(1, 4):
        for w, opt in ((w1, mine), (w2, ref)):
            opt.zero_grad()
            (w ** 2).sum().backward()
            opt.step()
        buf = mine.state[w1]["momentum_buffer"]
        print(f"step={step}, momentum_buffer={buf.tolist()}")
        assert_close(w1, w2, rtol=0, atol=0)
        assert_close(buf, ref.state[w2]["momentum_buffer"], rtol=0, atol=0)

    print(f"PASS: device={w1.device}, dtype={w1.dtype}, values={w1.tolist()}")
