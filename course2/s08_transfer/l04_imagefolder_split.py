import argparse
import tempfile
from pathlib import Path

from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights

from common.seed import set_seed


def build_dataset(root: Path) -> ImageFolder:
    weights = ResNet18_Weights.DEFAULT
    ds = ImageFolder(root, transform=weights.transforms())
    return ds


def show_dataset(ds: ImageFolder, root: Path) -> None:
    print(f"photos: {len(ds)}")
    print(f"classes: {ds.classes}")
    print(f"class_to_idx: {ds.class_to_idx}")
    x, label = ds[0]
    print(f"tensor shape: {tuple(x.shape)}")
    print(f"label: {label}")
    print(f"label type: {type(label).__name__}")
    print("first five samples:")
    for path, label in ds.samples[:5]:
        print(f"{Path(path).relative_to(root)} {label}")


def show_empty_class_error() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        (root / "empty_class").mkdir()
        try:
            ImageFolder(root)
        except FileNotFoundError as e:
            print(f"empty class error: {e}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("assets/photo_classes")
    )
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    set_seed(args.seed)
    if not args.root.is_dir():
        print(f"Put photos in {args.root}/<class>/<session>_<n>.jpg")
        return

    ds = build_dataset(args.root)
    show_dataset(ds, args.root)
    show_empty_class_error()


if __name__ == "__main__":
    main()
