import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.seed import set_seed
from s07_cifar10.cifar_classifier.config import Config


def split_indices(
    n: int, val_size: int, seed: int,
) -> tuple[list[int], list[int]]:
    if not 0 < val_size < n:
        raise ValueError("val_size must be between 0 and n")
    indices = torch.randperm(
        n, generator=torch.Generator().manual_seed(seed),
    ).tolist()
    return indices[val_size:], indices[:val_size]


def compute_mean_std(dataset: Dataset) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    sum_c = torch.zeros(3, dtype=torch.float64)
    sq_sum_c = torch.zeros(3, dtype=torch.float64)
    pixel_count = 0
    for images, _ in loader:
        images = images.to(torch.float64)
        sum_c += images.sum(dim=(0, 2, 3))
        sq_sum_c += images.square().sum(dim=(0, 2, 3))
        pixel_count += images.shape[0] * images.shape[2] * images.shape[3]
    mean = sum_c / pixel_count
    std = (sq_sum_c / pixel_count - mean.square()).clamp_min(0).sqrt()
    return mean, std


def build_transforms(
    mean: torch.Tensor, std: torch.Tensor, augment: bool = True,
) -> tuple[v2.Compose, v2.Compose]:
    train_tf = v2.Compose([
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean.tolist(), std.tolist()),
    ])
    eval_tf = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean.tolist(), std.tolist()),
    ])
    return (train_tf if augment else eval_tf), eval_tf


def make_loaders(
    cfg: Config,
) -> tuple[DataLoader, DataLoader, torch.Tensor, torch.Tensor]:
    stats_tf = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    train_set = datasets.CIFAR10(
        root=cfg.data_dir, train=True, download=False, transform=stats_tf,
    )
    train_idx, val_idx = split_indices(len(train_set), cfg.val_size, cfg.seed)
    mean, std = compute_mean_std(Subset(train_set, train_idx))
    train_tf, eval_tf = build_transforms(mean, std, cfg.augment)
    train_set.transform = train_tf
    val_set = datasets.CIFAR10(
        root=cfg.data_dir, train=True, download=False, transform=eval_tf,
    )
    if cfg.subset is not None:
        train_idx = train_idx[:cfg.subset]
    train_loader = DataLoader(
        Subset(train_set, train_idx), batch_size=cfg.batch_size, shuffle=True,
    )
    val_loader = DataLoader(
        Subset(val_set, val_idx), batch_size=cfg.batch_size, shuffle=False,
    )
    return train_loader, val_loader, mean, std


def format_channels(values: torch.Tensor) -> str:
    return f"[{', '.join(f'{value:.4f}' for value in values.tolist())}]"


def main() -> None:
    cfg = Config()
    set_seed(cfg.seed)
    train_loader, val_loader, mean, std = make_loaders(cfg)
    print(f"Training samples: {len(train_loader.dataset)}")
    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"Mean (RGB): {format_channels(mean)}")
    print(f"Std  (RGB): {format_channels(std)}")
    images, labels = next(iter(train_loader))
    print(f"Image shape: {tuple(images.shape)}")
    print(f"Label shape: {tuple(labels.shape)}")
    print(f"First 5 validation indices: {val_loader.dataset.indices[:5]}")


if __name__ == "__main__":
    main()
