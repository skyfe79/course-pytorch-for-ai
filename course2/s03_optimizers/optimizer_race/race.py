import torch

from s03_optimizers.optimizer_race.optimizers import (
    Adam,
    AdamW,
    Momentum,
    RMSProp,
    SGD,
)
from s03_optimizers.optimizer_race.surfaces import START_POINT, rosenbrock


STEPS = 500
PAIRS = {
    "sgd": (SGD, torch.optim.SGD, dict(lr=1e-3)),
    "momentum": (Momentum, torch.optim.SGD, dict(lr=1e-3, momentum=0.9)),
    "rmsprop": (
        RMSProp,
        torch.optim.RMSprop,
        dict(lr=1e-2, alpha=0.99, eps=1e-8),
    ),
    "adam": (
        Adam,
        torch.optim.Adam,
        dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-8),
    ),
    "adamw": (
        AdamW,
        torch.optim.AdamW,
        dict(lr=1e-2, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01),
    ),
}


def run(opt_cls, start, steps, **hparams):
    p = torch.tensor(start, dtype=torch.float64, requires_grad=True)
    opt = opt_cls([p], **hparams)
    path = [p.detach().clone()]
    for _ in range(steps):
        opt.zero_grad()
        loss = rosenbrock(p)
        loss.backward()
        opt.step()
        path.append(p.detach().clone())
    return torch.stack(path)


def race(steps=STEPS):
    paths = {}
    for name, (mine_cls, torch_cls, hparams) in PAIRS.items():
        mine_path = run(mine_cls, START_POINT, steps, **hparams)
        torch_path = run(torch_cls, START_POINT, steps, **hparams)
        assert torch.isfinite(mine_path).all(), f"{name}: non-finite path"
        torch.testing.assert_close(mine_path, torch_path)
        x, y = mine_path[-1].tolist()
        value = rosenbrock(mine_path[-1]).item()
        print(
            f"PASS {name}: steps={steps}, "
            f"final=({x:.6f}, {y:.6f}), f={value:.6f}"
        )
        paths[name] = mine_path
    return paths


if __name__ == "__main__":
    race()
    print(f"all {len(PAIRS)} optimizers match torch.optim on cpu float64")
