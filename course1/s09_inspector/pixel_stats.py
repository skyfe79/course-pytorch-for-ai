import torch
from torch.utils.data import DataLoader


BATCH_SIZE = 1000


def pixel_mean_std(dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    pixel_count = 0
    pixel_sum = 0.0
    pixel_square_sum = 0.0

    for images, _ in loader:
        images = images.to(torch.float64)
        pixel_count += images.numel()
        pixel_sum += images.sum().item()
        pixel_square_sum += images.square().sum().item()

    if pixel_count == 0:
        raise ValueError("dataset must contain at least one pixel")

    mean = pixel_sum / pixel_count
    variance = pixel_square_sum / pixel_count - mean ** 2
    std = max(variance, 0.0) ** 0.5
    return mean, std
