import json

import matplotlib.pyplot as plt
import torch

from common.plotting import save_figure
from s04_generalization.overfitting_lab import baseline, cures, data
from s04_generalization.overfitting_lab.cures import CURES, OUT_DIR

Y_LIM = (-2, 2)
CURVE_STYLES = {
    "baseline": ("tab:blue", "-"),
    "more_data": ("tab:orange", "--"),
    "weight_decay": ("tab:green", "-."),
    "dropout": ("tab:red", ":"),
    "early_stop": ("tab:purple", (0, (5, 1, 1, 1, 1, 1))),
}


def collect_results():
    model, _, _, (x_test, y_test) = baseline.train_baseline()
    results = {"baseline": baseline.mse(model, x_test, y_test)}
    models = {"baseline": model}
    for name in CURES:
        model, result = cures.run(name)
        results[name] = result["test_err"]
        models[name] = model
    return results, models


def print_table(results):
    baseline_err = results["baseline"]
    print(f"{'name':<14} | {'test MSE':>12} | {'ratio vs baseline':>18}")
    for name, test_err in results.items():
        ratio = test_err / baseline_err
        print(f"{name:<14} | {test_err:>12.4f} | {ratio:>17.2f}x")


def plot_bars(results, path):
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(list(results), list(results.values()))
    for bar, test_err in zip(bars, results.values()):
        ax.annotate(
            f"{test_err:.4f}",
            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
            xytext=(0, 4),
            textcoords="offset points",
            ha="center",
            va="bottom",
        )
    ax.axhline(
        results["baseline"], color="black", linestyle="--", label="baseline"
    )
    ax.set_ylabel("test MSE")
    ax.set_title("Test MSE by overfitting cure")
    ax.margins(y=0.15)
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)


def plot_curves(models, x_test, y_test, true_fn, path):
    grid = torch.linspace(-1, 1, 200).unsqueeze(1)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(
        x_test[:, 0], y_test[:, 0], s=10, color="lightgray", alpha=0.6,
        label="test points",
    )
    ax.plot(
        grid[:, 0], true_fn(grid)[:, 0], color="black", linewidth=2,
        label="true function",
    )
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            predicted = model(grid)
        color, linestyle = CURVE_STYLES[name]
        ax.plot(
            grid[:, 0], predicted[:, 0], color=color, linestyle=linestyle,
            label=name,
        )
    ax.set_xlim(-1, 1)
    ax.set_ylim(*Y_LIM)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Prediction curves by overfitting cure")
    ax.legend()
    fig.tight_layout()
    return save_figure(fig, path)


def main():
    results, models = collect_results()
    print_table(results)
    bar_path = plot_bars(results, OUT_DIR / "cure_bars.png")
    print(bar_path)

    x_test, y_test = data.make_test()
    curve_path = plot_curves(
        models, x_test, y_test, data.true_fn, OUT_DIR / "cure_curves.png"
    )
    print(curve_path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUT_DIR / "report.json"
    result_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(result_path)


if __name__ == "__main__":
    main()
