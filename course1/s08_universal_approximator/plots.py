from pathlib import Path

import matplotlib.pyplot as plt
import torch


def plot_snapshots(x, y, snapshots, path):
    columns = min(3, len(snapshots))
    rows = (len(snapshots) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows,
        columns,
        figsize=(5 * columns, 3.5 * rows),
        sharex=True,
        sharey=True,
        squeeze=False,
        layout="constrained",
    )
    x_values = x.reshape(-1).numpy()
    y_values = y.reshape(-1).numpy()
    for ax, (step, prediction) in zip(axes.flat, sorted(snapshots.items())):
        ax.scatter(x_values, y_values, s=8, alpha=0.3, label="Training data")
        ax.plot(x_values, y_values, alpha=0.6, label="Noisy target")
        ax.plot(x_values, prediction.reshape(-1).numpy(), label="MLP prediction")
        ax.set_title(f"step {step}")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.legend()
    fig.savefig(path, dpi=150)


def main():
    saved = torch.load("outputs/snapshots.pt", weights_only=True)
    Path("outputs").mkdir(exist_ok=True)
    path = Path("outputs/snapshots.png")
    plot_snapshots(saved["x"], saved["y"], saved["snapshots"], path)
    print(f"saved: {path}")
    plt.show()


if __name__ == "__main__":
    main()
