from pathlib import Path

import matplotlib.pyplot as plt

from s07_first_models.boundary_explorer.boundary import paint_boundary
from s07_first_models.boundary_explorer.datasets import make_moons, make_rings
from s07_first_models.boundary_explorer.features import add_quadratic_features
from s07_first_models.boundary_explorer.models import SoftmaxRegression
from s07_first_models.boundary_explorer.train import accuracy, fit, loss_for


def main():
    n = 300
    seed = 0
    lr = 0.1
    epochs = 2000
    datasets = [
        ("moons", make_moons(n, seed)),
        ("rings", make_rings(n, seed)),
    ]
    baseline = {}
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    for col, (name, (X, y)) in enumerate(datasets):
        model = SoftmaxRegression(X.shape[1], 2, seed)
        fit(
            model, X, model.target(y), loss_for(model), lr, epochs,
            log_every=0,
        )
        acc = accuracy(model, X, y)
        baseline[name] = acc
        print(f"{name}  raw W {tuple(model.W.shape)}  acc {acc:.3f}")
        ax = axes[0, col]
        paint_boundary(model.scores, X, y, ax)
        ax.set_title(f"{name} / raw  acc {acc:.3f}")

    after = {}
    for col, (name, (X, y)) in enumerate(datasets):
        features = add_quadratic_features(X)
        model = SoftmaxRegression(features.shape[1], 2, seed)
        fit(
            model, features, model.target(y), loss_for(model), lr, epochs,
            log_every=0,
        )
        acc = accuracy(model, features, y)
        after[name] = acc
        print(f"{name}  features W {tuple(model.W.shape)}  acc {acc:.3f}")
        ax = axes[1, col]
        paint_boundary(
            lambda points: model.scores(add_quadratic_features(points)),
            X, y, ax,
        )
        ax.set_title(f"{name} / x, y, x^2, xy  acc {acc:.3f}")

    print(f"{'dataset':<10}{'before':>12}{'after':>12}")
    for name, _ in datasets:
        print(f"{name:<10}{baseline[name]:12.3f}{after[name]:12.3f}")

    fig.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    output_path = Path("outputs/before_after_boundaries.png")
    fig.savefig(output_path)
    print(f"saved {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
