import argparse

import torch
from torchvision import datasets
from torchvision.transforms import v2

from common.seed import set_seed
from s07_cifar10.l03_channel_stats import (
    compute_channel_stats,
    format_channels,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    set_seed(0)
    mean, std = compute_channel_stats(quick=args.quick)
    stats_source = "first 5000" if args.quick else "all 50000"
    print(f"Stats source: {stats_source} train images")
    print(f"Mean (RGB): {format_channels(mean)}")
    print(f"Std  (RGB): {format_channels(std)}")

    train_tf = v2.Compose([
        v2.RandomCrop(32, padding=4),
        v2.RandomHorizontalFlip(),
        v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean.tolist(), std.tolist()),
    ])
    wrong_tf = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean.tolist(), std.tolist()),
        v2.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
    ])
    train_set = datasets.CIFAR10(root="data", train=True, download=False)
    image, label = train_set[0]
    print(f"Sample: index 0, class {train_set.classes[label]}")

    set_seed(0)
    correct = train_tf(image)
    print(f"Correct: shape {tuple(correct.shape)}, dtype {correct.dtype}")
    print(
        f"Correct: min {correct.min().item():.4f}, "
        f"max {correct.max().item():.4f}"
    )
    channel_mean = correct.mean(dim=(1, 2))
    print(f"Correct channel mean (RGB): {format_channels(channel_mean)}")

    before_jitter = v2.Compose(wrong_tf.transforms[:-1])(image)
    print(
        f"Wrong ColorJitter input: min {before_jitter.min().item():.4f}, "
        f"max {before_jitter.max().item():.4f}, "
        f"negative fraction {(before_jitter < 0).float().mean().item():.4f}"
    )
    set_seed(0)
    wrong = wrong_tf(image)
    print(f"Wrong: min {wrong.min().item():.4f}, max {wrong.max().item():.4f}")
    print(
        f"Exact 0 fraction: "
        f"correct {(correct == 0).float().mean().item():.4f}, "
        f"wrong {(wrong == 0).float().mean().item():.4f}"
    )
    print(
        f"Exact 1 fraction: "
        f"correct {(correct == 1).float().mean().item():.4f}, "
        f"wrong {(wrong == 1).float().mean().item():.4f}"
    )


if __name__ == "__main__":
    main()
