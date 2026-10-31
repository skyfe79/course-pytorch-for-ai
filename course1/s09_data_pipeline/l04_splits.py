import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import v2


DATA_ROOT = "data"


def pixel_mean_std(dataset):
    loader = DataLoader(dataset, batch_size=1000, shuffle=False)
    pixel_count = 0
    pixel_sum = 0.0
    pixel_square_sum = 0.0

    for images, _ in loader:
        images = images.to(torch.float64)
        pixel_count += images.numel()
        pixel_sum += images.sum().item()
        pixel_square_sum += images.square().sum().item()

    mean = pixel_sum / pixel_count
    variance = pixel_square_sum / pixel_count - mean ** 2
    std = variance ** 0.5
    return mean, std


def main():
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    dataset = datasets.FashionMNIST(
        root=DATA_ROOT, train=True, transform=transform, download=True
    )
    train_ds, val_ds = random_split(
        dataset, [55000, 5000], generator=torch.Generator().manual_seed(0)
    )

    all_mean, all_std = pixel_mean_std(dataset)
    train_mean, train_std = pixel_mean_std(train_ds)

    print(f"{'all data (60000)':<20} mean={all_mean:.6f} std={all_std:.6f}")
    print(f"{'train only (55000)':<20} mean={train_mean:.6f} std={train_std:.6f}")
    print(
        f"{'absolute difference':<20} "
        f"mean={abs(all_mean - train_mean):.6f} "
        f"std={abs(all_std - train_std):.6f}"
    )

    normalize = v2.Normalize(mean=[train_mean], std=[train_std])
    print(normalize)
    image, _ = val_ds[0]
    normalized_image = normalize(image)
    print(
        f"validation sample: min={normalized_image.min().item():.6f} "
        f"max={normalized_image.max().item():.6f}"
    )


if __name__ == "__main__":
    main()
