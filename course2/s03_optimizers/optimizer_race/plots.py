import matplotlib.pyplot as plt
import numpy as np

from common.plotting import save_figure
from s03_optimizers.optimizer_race.race import race
from s03_optimizers.optimizer_race.surfaces import MINIMUM, START_POINT, rosenbrock


def plot_paths(paths, out_path):
    paths = {name: path.detach().cpu().numpy() for name, path in paths.items()}
    points = np.concatenate([np.array([START_POINT, MINIMUM]), *paths.values()])
    lo = np.minimum([-2, -1], points.min(axis=0) - 0.2)
    hi = np.maximum([2, 3], points.max(axis=0) + 0.2)
    xx, yy = np.meshgrid(
        np.linspace(lo[0], hi[0], 400),
        np.linspace(lo[1], hi[1], 400),
    )
    zz = rosenbrock((xx, yy))
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.contour(
        xx, yy, zz, levels=np.geomspace(0.1, zz.max(), 24),
        colors="0.75", linewidths=0.7,
    )
    for name, path in paths.items():
        ax.plot(path[:, 0], path[:, 1], label=name, linewidth=1.5)
    ax.scatter(*START_POINT, marker="X", color="black", s=80, label="start", zorder=3)
    ax.scatter(*MINIMUM, marker="*", color="black", s=140, label="minimum", zorder=3)
    ax.set_xlim(lo[0], hi[0])
    ax.set_ylim(lo[1], hi[1])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Optimizer paths on Rosenbrock")
    ax.legend()
    return save_figure(fig, out_path)


if __name__ == "__main__":
    paths = race()
    out_path = plot_paths(paths, "outputs/optimizer_race/paths.png")
    print(f"saved {out_path}")
