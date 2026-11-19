import matplotlib.pyplot as plt
from torchvision import datasets
from torchvision.transforms import v2

from common.plotting import save_figure
from common.seed import set_seed

AUGMENTATIONS = {
    "crop": v2.RandomCrop(32, padding=4),
    "flip": v2.RandomHorizontalFlip(p=0.5),
    "jitter": v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
}


def choose_indices(targets, count: int = 4) -> list[int]:
    indices = []
    seen = set()
    for index, target in enumerate(targets):
        if target not in seen:
            indices.append(index)
            seen.add(target)
        if len(indices) == count:
            break
    return indices


def plot_grid(samples):
    fig, axes = plt.subplots(
        len(samples), len(AUGMENTATIONS) + 1,
        figsize=(10, 2.5 * len(samples)), squeeze=False,
    )
    for row, (photo, class_name) in enumerate(samples):
        images = [photo] + [
            transform(photo) for transform in AUGMENTATIONS.values()
        ]
        for col, (title, image) in enumerate(
            zip(["original", *AUGMENTATIONS], images)
        ):
            ax = axes[row, col]
            ax.imshow(image, interpolation="nearest")
            ax.axis("off")
            if row == 0:
                ax.set_title(title)
        axes[row, 0].text(
            -0.08, 0.5, class_name, transform=axes[row, 0].transAxes,
            ha="right", va="center",
        )
    fig.tight_layout()
    return save_figure(fig, "outputs/s07_cifar10/augment_grid.png")


def plot_repeats(photo, repeats: int = 6):
    fig, axes = plt.subplots(
        len(AUGMENTATIONS), repeats + 1,
        figsize=(2 * (repeats + 1), 6), squeeze=False,
    )
    for row, (name, transform) in enumerate(AUGMENTATIONS.items()):
        images = [photo] + [transform(photo) for _ in range(repeats)]
        for col, image in enumerate(images):
            ax = axes[row, col]
            ax.imshow(image, interpolation="nearest")
            ax.axis("off")
            if row == 0:
                ax.set_title("original" if col == 0 else f"call {col}")
        axes[row, 0].text(
            -0.08, 0.5, name, transform=axes[row, 0].transAxes,
            ha="right", va="center",
        )
    fig.tight_layout()
    return save_figure(fig, "outputs/s07_cifar10/augment_repeats.png")


def main() -> None:
    set_seed(0)
    train_set = datasets.CIFAR10(root="data", train=True, download=False)
    print(
        f"Train set: {len(train_set)} images, "
        f"{len(train_set.classes)} classes"
    )
    indices = choose_indices(train_set.targets)
    samples = []
    for index in indices:
        photo, target = train_set[index]
        class_name = train_set.classes[target]
        samples.append((photo, class_name))
        print(f"Sample: index {index}, class {class_name}")
    grid_path = plot_grid(samples)
    print(f"Saved: {grid_path}")
    repeats_path = plot_repeats(samples[0][0])
    print(f"Saved: {repeats_path}")


if __name__ == "__main__":
    main()
