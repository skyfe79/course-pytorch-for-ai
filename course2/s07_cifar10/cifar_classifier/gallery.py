import argparse
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from common.device import get_device
from common.plotting import save_figure
from common.seed import set_seed
from s07_cifar10.cifar_classifier.config import Config, full_config
from s07_cifar10.cifar_classifier.data import make_loaders
from s07_cifar10.cifar_classifier.model import build_model
from s07_cifar10.cifar_classifier.train import run_dir_for
from s07_cifar10.l05_per_class_accuracy import per_class_accuracy
from s07_cifar10.l06_error_gallery import collect_errors, denormalize

GRID_PATH = Path("outputs/s07_cifar10/cifar_classifier/full_error_grid.png")


def load_model(cfg: Config, device) -> nn.Module:
    path = run_dir_for(cfg.run_name) / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"Missing model weights: {path}. Run "
            "python -m s07_cifar10.cifar_classifier.ablation "
            "--only baseline full first."
        )
    model = build_model(cfg)
    model.load_state_dict(torch.load(path, map_location=device))
    return model.to(device)


def compare_per_class(
    models: dict[str, nn.Module], loader, device, class_names,
) -> dict[str, torch.Tensor]:
    accuracies = {}
    overall = {}
    for name, model in models.items():
        correct, total = per_class_accuracy(
            model, loader, device, num_classes=len(class_names),
        )
        accuracies[name] = correct.to(torch.float64) / total
        overall[name] = correct.sum().to(torch.float64) / total.sum()
    print(f"{'class':<12} {'baseline':>10} {'full':>10} {'change':>10}")
    for index, name in enumerate(class_names):
        baseline = accuracies["baseline"][index].item()
        full = accuracies["full"][index].item()
        print(
            f"{name:<12} {baseline:>10.4f} {full:>10.4f} "
            f"{full - baseline:>+10.4f}"
        )
    baseline = overall["baseline"].item()
    full = overall["full"].item()
    print(
        f"{'overall':<12} {baseline:>10.4f} {full:>10.4f} "
        f"{full - baseline:>+10.4f}"
    )
    return accuracies


def plot_error_grid(errors, class_names, mean, std, path) -> Path:
    fig, axes = plt.subplots(4, 6, figsize=(12, 8), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, true_label, pred_label) in zip(axes.flat, errors[:24]):
        restored = denormalize(image, mean, std)
        ax.imshow(restored.permute(1, 2, 0))
        true = class_names[true_label]
        pred = class_names[pred_label]
        ax.set_title(f"{true} → {pred}", fontsize=9)
    if not errors:
        fig.suptitle("No misclassified samples")
    fig.tight_layout()
    return save_figure(fig, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", type=int, default=Config().subset)
    args = parser.parse_args()
    if args.subset is not None and args.subset < 0:
        parser.error("--subset must be non-negative; use 0 for the full split")
    set_seed(0)
    device = get_device()
    cfg = Config(subset=args.subset or None)
    _, val_loader, mean, std = make_loaders(cfg)
    class_names = val_loader.dataset.dataset.classes
    models = {
        "baseline": load_model(cfg, device),
        "full": load_model(full_config(subset=cfg.subset), device),
    }
    compare_per_class(models, val_loader, device, class_names)
    errors = collect_errors(models["full"], val_loader, device)
    print(f"Full model errors: {len(errors)} / {len(val_loader.dataset)}")
    pair_counts = Counter((true, pred) for _, true, pred in errors)
    print("Most common true → pred pairs:")
    for (true, pred), count in pair_counts.most_common(5):
        print(f"{class_names[true]} → {class_names[pred]}  {count}")
    path = plot_error_grid(errors, class_names, mean, std, GRID_PATH)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
