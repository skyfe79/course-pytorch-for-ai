import csv
import math
from pathlib import Path

from s03_optimizers.optimizer_race.race import PAIRS, STEPS, run
from s03_optimizers.optimizer_race.surfaces import START_POINT, rosenbrock


LR_GRID = [1e-4, 1e-3, 1e-2, 1e-1]
DIVERGE_LOSS = rosenbrock(START_POINT)
CSV_PATH = Path("runs/optimizer_race/lr_sweep.csv")


def sweep(steps=STEPS):
    rows = []
    for name, (mine_cls, _, hparams) in PAIRS.items():
        for lr in LR_GRID:
            path = run(mine_cls, START_POINT, steps, **(hparams | {"lr": lr}))
            final_loss = rosenbrock(path[-1]).item()
            rows.append({
                "optimizer": name,
                "lr": lr,
                "final_loss": final_loss,
                "diverged": not math.isfinite(final_loss) or final_loss > DIVERGE_LOSS,
            })
    CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with CSV_PATH.open("w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["optimizer", "lr", "final_loss", "diverged"]
        )
        writer.writeheader()
        writer.writerows(rows)
    return rows


if __name__ == "__main__":
    rows = sweep()
    print(f"{'optimizer':<12}" + "".join(f"{lr:>12g}" for lr in LR_GRID))
    for name in PAIRS:
        cells = [
            "diverged" if row["diverged"] else f"{row['final_loss']:.4g}"
            for row in rows if row["optimizer"] == name
        ]
        print(f"{name:<12}" + "".join(f"{cell:>12}" for cell in cells))
    print(f"saved {CSV_PATH}")
