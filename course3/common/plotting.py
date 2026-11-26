import csv
from pathlib import Path

import matplotlib.pyplot as plt


def save_figure(fig, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_run(run_dir, keys=("train_loss", "val_loss"), ax=None):
    with (run_dir / "log.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    epochs = [int(row["epoch"]) for row in rows]
    if ax is None:
        fig, ax = plt.subplots()
    for key in keys:
        ax.plot(epochs, [float(row[key]) for row in rows], label=key)
    ax.set_xticks(epochs)
    ax.set_xlabel("epoch")
    ax.legend()
    return ax
