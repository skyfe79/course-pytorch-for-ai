import torch
from torch.testing import assert_close

from s03_optimizers.l06_adam import Adam


class AdamW(Adam):
    def __init__(
        self,
        params,
        lr=1e-3,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=0.01,
    ):
        super().__init__(params, lr=lr, betas=betas, eps=eps)
        self.defaults["weight_decay"] = weight_decay
        for group in self.param_groups:
            group.setdefault("weight_decay", weight_decay)

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.mul_(1 - group["lr"] * group["weight_decay"])
        return super().step()


@torch.no_grad()
def add_l2_penalty(optimizer, wd):
    for group in optimizer.param_groups:
        for p in group["params"]:
            if p.grad is not None:
                p.grad.add_(p, alpha=wd)


if __name__ == "__main__":
    def rounded(tensor):
        return [round(value, 6) for value in tensor.tolist()]

    lr, wd = 0.01, 0.01
    initial = torch.tensor([1.0, 1.0], device="cpu", dtype=torch.float64)
    target = torch.full_like(initial, 2.0)
    scales = torch.tensor([100.0, 0.001], device="cpu", dtype=torch.float64)
    l2, adamw, torch_l2, torch_adamw, plain = [
        initial.clone().requires_grad_(True) for _ in range(5)
    ]
    mine_l2 = Adam([l2], lr=lr)
    mine_w = AdamW([adamw], lr=lr, weight_decay=wd)
    ref_l2 = torch.optim.Adam([torch_l2], lr=lr, weight_decay=wd)
    ref_w = torch.optim.AdamW([torch_adamw], lr=lr, weight_decay=wd)
    plain_opt = Adam([plain], lr=lr)
    runs = (
        (l2, mine_l2),
        (adamw, mine_w),
        (torch_l2, ref_l2),
        (torch_adamw, ref_w),
        (plain, plain_opt),
    )

    print(f"device={initial.device}, dtype={initial.dtype}, wd={wd}")
    print(f"loss = 0.5 * sum(scales * (p - 2)**2), scales={rounded(scales)}")
    print("step | lr | Adam+L2 | AdamW")
    for step in range(1, 6):
        if step == 4:
            for _, opt in runs:
                opt.param_groups[0]["lr"] = lr / 2

        for p, opt in runs:
            opt.zero_grad()
            (0.5 * scales * (p - target).square()).sum().backward()
            if opt is mine_l2:
                add_l2_penalty(opt, wd)
            opt.step()

        for p, ref_p, opt, ref_opt in (
            (l2, torch_l2, mine_l2, ref_l2),
            (adamw, torch_adamw, mine_w, ref_w),
        ):
            assert_close(p, ref_p)
            for key in ("exp_avg", "exp_avg_sq"):
                assert_close(opt.state[p][key], ref_opt.state[ref_p][key])

        if step == 1:
            first_grad = plain.grad.detach().clone()
            beta2 = mine_l2.param_groups[0]["betas"][1]
            first_l2_denom = (
                mine_l2.state[l2]["exp_avg_sq"] / (1 - beta2)
            ).sqrt() + mine_l2.param_groups[0]["eps"]
            first_l2_extra = (plain - l2).detach().clone()
            first_w_extra = (plain - adamw).detach().clone()

        current_lr = mine_w.param_groups[0]["lr"]
        print(f"{step:4d} | {current_lr:.3f} | "
              f"{rounded(l2)} | {rounded(adamw)}")

    print(f"first raw grad={rounded(first_grad)}")
    print(f"first L2 sqrt(v_hat)+eps={rounded(first_l2_denom)}")
    print(f"first extra shrink vs plain Adam: L2={rounded(first_l2_extra)}, "
          f"AdamW={rounded(first_w_extra)}")
    assert_close(first_w_extra, lr * wd * initial)
    assert not torch.allclose(l2, adamw)
    difference = (l2 - adamw).abs().max().item()
    print(f"PASS: Adam+L2 != AdamW, max_abs_diff={difference:.6f}")
    print("PASS: Adam+L2 == torch.optim.Adam(weight_decay=0.01), "
          "parameters and moments")
    print("PASS: custom AdamW == torch.optim.AdamW(weight_decay=0.01), "
          "parameters and moments")
    print("PASS: current lr changed 0.010 -> 0.005 at step=4, "
          "steps=5, tolerance=default float64")
