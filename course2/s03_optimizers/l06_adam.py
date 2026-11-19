import torch
from torch.optim import Optimizer
from torch.testing import assert_close


class Adam(Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m, v = state["exp_avg"], state["exp_avg_sq"]
                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(p.grad, p.grad, value=1 - beta2)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(group["eps"]), value=-group["lr"])


if __name__ == "__main__":
    def rounded(tensor):
        return [round(value, 6) for value in tensor.tolist()]

    w = torch.tensor([1.0, -2.0, 3.0], dtype=torch.float64, requires_grad=True)
    opt = Adam([w])
    beta1, beta2 = opt.param_groups[0]["betas"]
    for t in range(1, 4):
        opt.zero_grad()
        (w ** 2).sum().backward()
        opt.step()
        m, v = opt.state[w]["exp_avg"], opt.state[w]["exp_avg_sq"]
        m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
        print(f"t={t}, grad={rounded(w.grad)}, m={rounded(m)}, "
              f"1-beta1**t={1 - beta1 ** t:.3f}, m_hat={rounded(m_hat)}")
        if t == 1:
            uncorrected = 1e-3 * m / (v.sqrt() + 1e-8)
            corrected = 1e-3 * m_hat / (v_hat.sqrt() + 1e-8)
    print(f"first step uncorrected={rounded(uncorrected)}")
    print(f"first step corrected={rounded(corrected)}")

    for values, steps in (([1.0, -2.0, 3.0], 5), ([1e-4, -2e-4, 3e-4], 1)):
        w1 = torch.tensor(values, dtype=torch.float64, requires_grad=True)
        w2 = w1.detach().clone().requires_grad_(True)
        mine = Adam([w1], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        ref = torch.optim.Adam([w2], lr=1e-3, betas=(0.9, 0.999), eps=1e-8)
        for step in range(1, steps + 1):
            for w, opt in ((w1, mine), (w2, ref)):
                opt.zero_grad()
                (w ** 2).sum().backward()
                opt.step()
            assert_close(w1, w2)
            for key in ("exp_avg", "exp_avg_sq"):
                assert_close(mine.state[w1][key], ref.state[w2][key])
        print(f"PASS: device={w1.device}, dtype={w1.dtype}, "
              f"values={w1.tolist()}, steps={steps}, tolerance=default float64")
        if steps == 1:
            m, v = mine.state[w1]["exp_avg"], mine.state[w1]["exp_avg_sq"]
            m_hat, v_hat = m / (1 - beta1), v / (1 - beta2)
            inside = torch.tensor(values, dtype=torch.float64)
            inside -= 1e-3 * m_hat / torch.sqrt(v_hat + 1e-8)
            try:
                assert_close(inside, w2)
            except AssertionError:
                print(f"eps inside sqrt: mismatch inside={inside[0].item()}, "
                      f"torch={w2[0].item()}")
            else:
                raise AssertionError("eps inside sqrt unexpectedly matched")
