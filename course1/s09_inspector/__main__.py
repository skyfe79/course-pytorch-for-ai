from pathlib import Path

from s09_inspector.datasets import load_fashion_mnist
from s09_inspector.grid import save_sample_grid


DATA_ROOT = "data"
PER_CLASS = 8
GRID_PATH = Path("outputs/inspector_grid.png")


def main():
    dataset = load_fashion_mnist(DATA_ROOT)
    Path("outputs").mkdir(exist_ok=True)
    path = save_sample_grid(dataset, PER_CLASS, GRID_PATH)
    print(f"sample grid saved: {path}")


if __name__ == "__main__":
    main()
