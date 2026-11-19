import json

import matplotlib.pyplot as plt

from common.plotting import save_figure
from s04_generalization.overfitting_lab import baseline, cures
from s04_generalization.overfitting_lab.cures import CURES, OUT_DIR


def collect_results():
    model, _, _, (x_test, y_test) = baseline.train_baseline()
    results = {"baseline": baseline.mse(model, x_test, y_test)}
    for name in CURES:
        _, result = cures.run(name)
        results[name] = result["test_err"]
    return results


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


def main():
    results = collect_results()
    print_table(results)
    bar_path = plot_bars(results, OUT_DIR / "cure_bars.png")
    print(bar_path)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUT_DIR / "report.json"
    result_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(result_path)


if __name__ == "__main__":
    main()
