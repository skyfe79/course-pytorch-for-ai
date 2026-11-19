import csv
from pathlib import Path

import matplotlib.pyplot as plt

from common.plotting import save_figure


def plot_layer_histograms(
    values_by_layer, title, out_path, layers_to_show=(1, 5, 10, 15, 20),
):
    fig, axes = plt.subplots(
        1, len(layers_to_show), figsize=(3 * len(layers_to_show), 3),
        squeeze=False,
    )
    for ax, i in zip(axes[0], layers_to_show):
        ax.hist(values_by_layer[f"layer{i}"].flatten().numpy(), bins=50)
        ax.set_title(f"layer {i}")
    fig.suptitle(title)
    fig.tight_layout()
    return save_figure(fig, out_path)


def compare_runs(names, out_path, run_root=Path("runs/net_doctor")):
    fig, ax = plt.subplots()
    all_epochs = set()
    for name in names:
        log_path = Path(run_root) / name / "log.csv"
        if not log_path.exists():
            continue
        with log_path.open(newline="") as f:
            rows = list(csv.DictReader(f))
        epochs = [int(row["epoch"]) for row in rows]
        losses = [float(row["train_loss"]) for row in rows]
        ax.plot(epochs, losses, label=name)
        all_epochs.update(epochs)
    ax.set_xticks(sorted(all_epochs))
    ax.set_xlabel("epoch")
    ax.set_ylabel("train_loss")
    if ax.lines:
        ax.legend()
    fig.tight_layout()
    return save_figure(fig, out_path)
