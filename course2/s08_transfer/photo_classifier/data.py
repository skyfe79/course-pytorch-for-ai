import argparse
from collections import Counter, defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
from torchvision.models import ResNet18_Weights


def session_of(path: str | Path) -> str:
    return Path(path).stem.rsplit("_", 1)[0]


def session_key(dataset: ImageFolder, index: int) -> tuple[str, str]:
    path, label = dataset.samples[index]
    return dataset.classes[label], session_of(path)


def split_by_session(
    dataset: ImageFolder,
    ratios: tuple[float, float, float],
    seed: int,
) -> tuple[Subset, Subset, Subset]:
    groups: defaultdict[tuple[str, str], list[int]] = defaultdict(list)
    for index in range(len(dataset)):
        groups[session_key(dataset, index)].append(index)

    split_indices: tuple[list[int], list[int], list[int]] = ([], [], [])
    generator = torch.Generator().manual_seed(seed)
    for class_name in dataset.classes:
        sessions = sorted(
            session for name, session in groups if name == class_name
        )
        order = torch.randperm(len(sessions), generator=generator).tolist()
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

    train_indices, val_indices, test_indices = split_indices
    return (
        Subset(dataset, train_indices),
        Subset(dataset, val_indices),
        Subset(dataset, test_indices),
    )


def check_no_overlap(splits: tuple[Subset, Subset, Subset]) -> None:
    train_keys, val_keys, test_keys = (
        {session_key(split.dataset, index) for index in split.indices}
        for split in splits
    )
    assert not train_keys & val_keys, "train/val sessions overlap"
    assert not train_keys & test_keys, "train/test sessions overlap"
    assert not val_keys & test_keys, "val/test sessions overlap"


def build_datasets(
    root: str | Path,
    seed: int,
    ratios: tuple[float, float, float] = (0.6, 0.2, 0.2),
) -> tuple[list[str], Subset, Subset, Subset]:
    dataset = ImageFolder(
        root, transform=ResNet18_Weights.DEFAULT.transforms(),
    )
    train, val, test = split_by_session(dataset, ratios, seed)
    check_no_overlap((train, val, test))
    return dataset.classes, train, val, test


def make_loaders(
    train: Subset,
    val: Subset,
    test: Subset,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True),
        DataLoader(val, batch_size=batch_size, shuffle=False),
        DataLoader(test, batch_size=batch_size, shuffle=False),
    )


def show_split_counts(splits: tuple[Subset, Subset, Subset]) -> None:
    for name, split in zip(("train", "val", "test"), splits):
        dataset = split.dataset
        sessions = {session_key(dataset, index) for index in split.indices}
        counts = Counter(dataset.samples[index][1] for index in split.indices)
        class_counts = {
            class_name: counts[label]
            for label, class_name in enumerate(dataset.classes)
        }
        print(
            f"{name}: photos={len(split)}, sessions={len(sessions)}, "
            f"per-class photos={class_counts}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--root", type=Path, default=Path("assets/photo_classes"),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not args.root.is_dir():
        print(f"Put photos in {args.root}/<class>/<session>_<n>.jpg")
        return

    _, train, val, test = build_datasets(args.root, args.seed)
    splits = (train, val, test)
    show_split_counts(splits)
    print("session overlap check: passed for train/val/test")
    _, train_again, val_again, test_again = build_datasets(
        args.root, args.seed,
    )
    repeated_splits = (train_again, val_again, test_again)
    identical = all(
        list(first.indices) == list(second.indices)
        for first, second in zip(splits, repeated_splits)
    )
    print(f"same-seed split indices identical: {identical}")
    loaders = make_loaders(train, val, test, args.batch_size)
    for name, loader in zip(("train", "val", "test"), loaders):
        print(f"{name} batches: {len(loader)}")


if __name__ == "__main__":
    main()
