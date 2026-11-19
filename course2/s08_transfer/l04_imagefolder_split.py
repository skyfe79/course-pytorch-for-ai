import argparse
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import Subset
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


def session_of(path: str | Path) -> str:
    return Path(path).stem.rsplit("_", 1)[0]


def session_key(ds: ImageFolder, index: int) -> tuple[str, str]:
    path, label = ds.samples[index]
    return ds.classes[label], session_of(path)


def leak_count(
    ds: ImageFolder, train_idx: list[int], test_idx: list[int]
) -> int:
    train_keys = {session_key(ds, index) for index in train_idx}
    test_keys = {session_key(ds, index) for index in test_idx}
    return len(train_keys & test_keys)


def show_random_split_leak(
    ds: ImageFolder, ratios: tuple[float, float, float], seed: int
) -> None:
    g = torch.Generator().manual_seed(seed)
    indices = torch.randperm(len(ds), generator=g).tolist()
    train_end = int(len(ds) * ratios[0])
    val_end = train_end + int(len(ds) * ratios[1])
    train_idx = indices[:train_end]
    test_idx = indices[val_end:]
    print(
        f"random train/test shared sessions: "
        f"{leak_count(ds, train_idx, test_idx)}"
    )


def split_by_session(
    ds: ImageFolder, ratios: tuple[float, float, float], seed: int
) -> tuple[Subset, Subset, Subset]:
    groups: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for index in range(len(ds)):
        groups[session_key(ds, index)].append(index)

    split_indices: tuple[list[int], list[int], list[int]] = ([], [], [])
    g = torch.Generator().manual_seed(seed)
    for class_name in ds.classes:
        sessions = sorted(
            session for name, session in groups if name == class_name
        )
        order = torch.randperm(len(sessions), generator=g).tolist()
        sessions = [sessions[index] for index in order]
        count = len(sessions)
        train_count = int(count * ratios[0])
        val_count = int(count * ratios[1])
        if count >= 3:
            train_count = min(max(1, train_count), count - 2)
            val_count = min(max(1, val_count), count - train_count - 1)
        val_end = train_count + val_count
        session_splits = (
            sessions[:train_count],
            sessions[train_count:val_end],
            sessions[val_end:],
        )
        for indices, selected in zip(split_indices, session_splits):
            for session in selected:
                indices.extend(groups[(class_name, session)])

    train_idx, val_idx, test_idx = split_indices
    return Subset(ds, train_idx), Subset(ds, val_idx), Subset(ds, test_idx)


def show_split_counts(
    ds: ImageFolder, splits: tuple[Subset, Subset, Subset]
) -> None:
    for name, split in zip(("train", "val", "test"), splits):
        sessions = {session_key(ds, index) for index in split.indices}
        counts = Counter(ds.samples[index][1] for index in split.indices)
        class_counts = {
            class_name: counts[label]
            for label, class_name in enumerate(ds.classes)
        }
        print(
            f"{name}: photos={len(split)}, sessions={len(sessions)}, "
            f"per-class photos={class_counts}"
        )


def check_no_overlap(splits: tuple[Subset, Subset, Subset]) -> None:
    train_keys, val_keys, test_keys = (
        {session_key(split.dataset, index) for index in split.indices}
        for split in splits
    )
    assert not train_keys & val_keys, "train/val sessions overlap"
    assert not train_keys & test_keys, "train/test sessions overlap"
    assert not val_keys & test_keys, "val/test sessions overlap"
    print("session overlap check: passed for train/val/test")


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
    ratios = (0.7, 0.15, 0.15)
    show_random_split_leak(ds, ratios, args.seed)
    splits = split_by_session(ds, ratios, args.seed)
    show_split_counts(ds, splits)
    check_no_overlap(splits)


if __name__ == "__main__":
    main()
