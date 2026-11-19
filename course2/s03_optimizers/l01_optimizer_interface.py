import torch
from torch.optim import Optimizer


class SGD(Optimizer):
    def __init__(self, params, lr=0.01):
        super().__init__(params, dict(lr=lr))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.add_(p.grad, alpha=-group["lr"])


if __name__ == "__main__":
    w = torch.tensor([1.0, -2.0, 3.0], requires_grad=True)
    b = torch.tensor([1.0], requires_grad=True)
    opt = SGD([w, b], lr=0.1)

    print(f"param groups: {len(opt.param_groups)}")
    print(f"group keys: {list(opt.param_groups[0].keys())}")
    print(f"lr: {opt.param_groups[0]['lr']}")
    print(f"params: {len(opt.param_groups[0]['params'])}")
    print(f"state before: {opt.state}")

    opt.zero_grad()
    loss = (w ** 2).sum() + (b ** 2).sum()
    loss.backward()
    opt.step()

    print(f"w after: {w.tolist()}")
    print(f"b after: {b.tolist()}")
    print(f"state after: {opt.state}")
