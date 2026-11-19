import torch

from s03_optimizers.optimizer_race.optimizers import AdamW
from s03_optimizers.optimizer_race.plots import plot_paths
from s03_optimizers.optimizer_race.race import STEPS, run
from s03_optimizers.optimizer_race.surfaces import START_POINT, rosenbrock


WEIGHT_DECAY = 0.1
LR = 1e-2


if __name__ == "__main__":
    paths = {
        "adam_l2": run(
            torch.optim.Adam, START_POINT, STEPS, lr=LR, weight_decay=WEIGHT_DECAY
        ),
        "adamw": run(
            AdamW, START_POINT, STEPS, lr=LR, weight_decay=WEIGHT_DECAY
        ),
    }
    out_path = plot_paths(paths, "outputs/optimizer_race/decay_paths.png")
    print(f"saved {out_path}")
    for name, path in paths.items():
        x, y = path[-1].tolist()
        value = rosenbrock(path[-1]).item()
        print(f"{name}: final=({x:.6f}, {y:.6f}), f={value:.6f}")
    distances = torch.linalg.vector_norm(paths["adam_l2"] - paths["adamw"], dim=1)
    split_steps = (distances > 0.05).nonzero().flatten()
    if split_steps.numel():
        print(f"paths split at step {split_steps[0].item()} (distance > 0.05)")
    else:
        print("paths do not split (distance <= 0.05)")
