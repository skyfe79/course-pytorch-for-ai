from pathlib import Path

import matplotlib.pyplot as plt

from s07_first_models.boundary_explorer.boundary import paint_boundary
from s07_first_models.boundary_explorer.datasets import (
    make_blobs,
    make_moons,
    make_rings,
)
from s07_first_models.boundary_explorer.models import (
    LinearRegression,
    LogisticRegression,
    SoftmaxRegression,
)
from s07_first_models.boundary_explorer.train import accuracy, fit, loss_for


def main():
    n = 300
    seed = 0
    lr = 0.1
    epochs = 2000
    datasets = [
        ("blobs", make_blobs(n, seed)),
        ("moons", make_moons(n, seed)),
        ("rings", make_rings(n, seed)),
    ]
    model_classes = [
        ("linear", LinearRegression),
        ("logistic", LogisticRegression),
        ("softmax", SoftmaxRegression),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    print(f"{'dataset':<10}{'linear':>12}{'logistic':>12}{'softmax':>12}")
    for row, (dataset_name, (X, y)) in enumerate(datasets):
        num_classes = int(y.max().item()) + 1
        accuracies = []
        for col, (model_name, model_class) in enumerate(model_classes):
            model = model_class(X.shape[1], num_classes, seed)
            fit(
                model, X, model.target(y), loss_for(model), lr, epochs,
                log_every=0,
            )
            acc = accuracy(model, X, y)
            accuracies.append(acc)
            ax = axes[row, col]
            paint_boundary(model.scores, X, y, ax)
            ax.set_title(f"{dataset_name} / {model_name}  acc {acc:.3f}")
        values = "".join(f"{acc:12.3f}" for acc in accuracies)
        print(f"{dataset_name:<10}{values}")

    fig.tight_layout()
    Path("outputs").mkdir(exist_ok=True)
    output_path = Path("outputs/compare_boundaries.png")
    fig.savefig(output_path)
    print(f"saved {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
