import torch
from torch.optim import Optimizer
from torch.testing import assert_close


class RMSProp(Optimizer):
    def __init__(self, params, lr=0.01, alpha=0.99, eps=1e-8):
        super().__init__(params, dict(lr=lr, alpha=alpha, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "square_avg" not in state:
                    state["square_avg"] = torch.zeros_like(p)
                sq = state["square_avg"]
                sq.mul_(group["alpha"]).addcmul_(p.grad, p.grad, value=1 - group["alpha"])
                denom = sq.sqrt().add_(group["eps"])
                p.addcdiv_(p.grad, denom, value=-group["lr"])


if __name__ == "__main__":
    w = torch.tensor([1.0, 0.01], dtype=torch.float64, requires_grad=True)
    opt = RMSProp([w], lr=0.01)
    (w ** 2).sum().backward()
    before = w.detach().clone()
    print(f"grad={w.grad.tolist()}")
    print(f"SGD step={(0.01 * w.grad).tolist()}")
    opt.step()
    print(f"RMSProp step={(before - w.detach()).tolist()}")

    w1 = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    mine = RMSProp([w1], lr=0.01, alpha=0.99, eps=1e-8)
    ref = torch.optim.RMSprop([w2], lr=0.01, alpha=0.99, eps=1e-8)

    for step in range(1, 4):
        for w, opt in ((w1, mine), (w2, ref)):
            opt.zero_grad()
            (w ** 2).sum().backward()
            opt.step()
        sq = mine.state[w1]["square_avg"]
        print(f"step={step}, square_avg={sq.tolist()}")
        assert_close(w1, w2, rtol=0, atol=0)
        assert_close(sq, ref.state[w2]["square_avg"], rtol=0, atol=0)

    print(f"PASS: device={w1.device}, dtype={w1.dtype}, values={w1.tolist()}")
