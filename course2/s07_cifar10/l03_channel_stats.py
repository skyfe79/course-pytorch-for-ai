import argparse

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.seed import set_seed


def load_train_set(quick: bool = False) -> Dataset:
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    train_set = datasets.CIFAR10(
        root="data", train=True, download=False, transform=transform,
    )
    if quick:
        return Subset(train_set, range(5000))
    return train_set


def accumulate_channel_stats(
    dataset: Dataset, batch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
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


def compute_channel_stats(
    batch_size: int = 256, *, quick: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return accumulate_channel_stats(load_train_set(quick), batch_size)


def format_channels(values: torch.Tensor) -> str:
    return f"[{', '.join(f'{value:.4f}' for value in values.tolist())}]"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    set_seed(0)
    train_set = load_train_set(quick=args.quick)
    print(f"Train images: {len(train_set)}")
    mean, std = accumulate_channel_stats(train_set, batch_size=256)
    print(f"Mean (RGB): {format_channels(mean)}")
    print(f"Std  (RGB): {format_channels(std)}")

    check_set = Subset(train_set, range(min(5000, len(train_set))))
    images, _ = next(iter(DataLoader(check_set, batch_size=len(check_set))))
    images = images.to(torch.float64)
    single_mean = images.mean(dim=(0, 2, 3))
    single_std = images.std(dim=(0, 2, 3), correction=0)
    batch_mean, batch_std = accumulate_channel_stats(check_set, batch_size=137)
    print(f"Check images: {len(check_set)}")
    print(
        f"Stacked: mean {format_channels(single_mean)}, "
        f"std {format_channels(single_std)}"
    )
    print(
        f"Batched: mean {format_channels(batch_mean)}, "
        f"std {format_channels(batch_std)}"
    )
    print(
        f"Match (allclose): mean {torch.allclose(single_mean, batch_mean)}, "
        f"std {torch.allclose(single_std, batch_std)}"
    )


if __name__ == "__main__":
    main()
