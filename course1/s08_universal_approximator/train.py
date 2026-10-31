from pathlib import Path

import torch
from torch import nn

from common.device import get_device
from common.seed import set_seed
from s08_universal_approximator.model import MLP
from s08_universal_approximator.target import DATA_SEED, DATA_SIZE, make_data


SNAPSHOT_STEPS = (0, 50, 200, 600, 1200, 2400)


def train(model, x, y, steps, snapshot_steps, lr=0.01, verbose=True):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    snapshot_steps = set(snapshot_steps)
    snapshots = {}

    for step in range(steps + 1):
        if step in snapshot_steps:
            with torch.no_grad():
                prediction = model(x)
                snapshots[step] = prediction.detach().cpu().clone()
                snapshot_loss = loss_fn(prediction, y).item()
            if verbose:
                print(f"{step:4d}  {snapshot_loss:.6f}")

        if step == steps:
            break

        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()

    with torch.no_grad():
        final_loss = loss_fn(model(x), y).item()
    return snapshots, final_loss


def main():
    set_seed(DATA_SEED)
    device = get_device()
    x, y = make_data(DATA_SIZE, DATA_SEED)
    model = MLP().to(device)
    x = x.to(device)
    y = y.to(device)
    snapshots, final_loss = train(
        model, x, y, steps=SNAPSHOT_STEPS[-1], snapshot_steps=SNAPSHOT_STEPS
    )

    Path("outputs").mkdir(exist_ok=True)
    path = Path("outputs/snapshots.pt")
    torch.save(
        {
            "x": x.detach().cpu().clone(),
            "y": y.detach().cpu().clone(),
            "snapshots": snapshots,
        },
        path,
    )
    print(f"saved: {path}")
    print(f"final MSE: {final_loss:.6f}")


if __name__ == "__main__":
    main()
