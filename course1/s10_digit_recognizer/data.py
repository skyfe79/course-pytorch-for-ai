import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets
from torchvision.transforms import v2


DATA_ROOT = "data"


def get_transform(mean=None, std=None):
    transforms = [
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ]
    if mean is not None and std is not None:
        transforms.append(v2.Normalize(mean=[mean], std=[std]))
    return v2.Compose(transforms)


def compute_stats(train_subset):
    loader = DataLoader(train_subset, batch_size=1000, shuffle=False)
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


def get_loaders(batch_size=64, seed=0):
    dataset = datasets.MNIST(
        root=DATA_ROOT,
        train=True,
        transform=get_transform(),
        download=True,
    )
    train_subset, val_subset = random_split(
        dataset,
        [55000, 5000],
        generator=torch.Generator().manual_seed(seed),
    )
    mean, std = compute_stats(train_subset)
    dataset.transform = get_transform(mean, std)

    test_dataset = datasets.MNIST(
        root=DATA_ROOT,
        train=False,
        transform=get_transform(mean, std),
        download=True,
    )
    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True
    )
    val_loader = DataLoader(
        val_subset, batch_size=batch_size, shuffle=False
    )
    test_loader = DataLoader(
        test_dataset, batch_size=batch_size, shuffle=False
    )
    return train_loader, val_loader, test_loader, mean, std


def main():
    train_loader, val_loader, test_loader, mean, std = get_loaders()
    print(f"train size: {len(train_loader.dataset)}")
    print(f"validation size: {len(val_loader.dataset)}")
    print(f"test size: {len(test_loader.dataset)}")
    print(f"train mean: {mean:.6f}")
    print(f"train std: {std:.6f}")

    images, labels = next(iter(train_loader))
    print(f"image shape: {tuple(images.shape)}, dtype: {images.dtype}")
    print(f"label shape: {tuple(labels.shape)}, dtype: {labels.dtype}")
    print(f"normalized batch min: {images.min().item():.6f}")
    print(f"normalized batch max: {images.max().item():.6f}")


if __name__ == "__main__":
    main()
