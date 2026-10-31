import argparse
from pathlib import Path

from s09_inspector.balance import class_distribution, print_distribution
from s09_inspector.datasets import load_fashion_mnist
from s09_inspector.folder_dataset import load_photo_folder
from s09_inspector.grid import save_sample_grid
from s09_inspector.pixel_stats import pixel_mean_std


DATA_ROOT = "data"
PER_CLASS = 8
GRID_PATH = Path("outputs/inspector_grid.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", nargs="?", type=Path)
    args = parser.parse_args()

    if args.folder is None:
        dataset = load_fashion_mnist(DATA_ROOT)
        grid_path = GRID_PATH
    else:
        folder = args.folder.resolve()
        dataset = load_photo_folder(folder)
        grid_path = Path("outputs") / f"inspector_grid_{folder.name}.png"

    Path("outputs").mkdir(exist_ok=True)
    path = save_sample_grid(dataset, PER_CLASS, grid_path)
    print(f"sample grid saved: {path}")
    if getattr(dataset, "has_labels", True):
        counts = class_distribution(dataset)
        print_distribution(counts)
    else:
        print(f"class distribution skipped: {args.folder} has no class folders")
    mean, std = pixel_mean_std(dataset)
    print(f"pixel mean: {mean:.4f}")
    print(f"pixel std: {std:.4f}")


if __name__ == "__main__":
    main()
