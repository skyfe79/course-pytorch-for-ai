from pathlib import Path

import torch
from PIL import Image
from torchvision.transforms import v2


PHOTO_PATH = Path("assets/filter_lab/gyeongbokgung_pond.jpg")


def load_photo(path: Path = PHOTO_PATH) -> torch.Tensor:
    if not path.exists():
        raise FileNotFoundError(f"Photo not found at {path}. Put a photo there.")

    transform = v2.Compose(
        [v2.ToImage(), v2.Grayscale(), v2.ToDtype(torch.float32, scale=True)]
    )
    with Image.open(path) as image:
        photo = transform(image)
    return photo.unsqueeze(0)


def main() -> None:
    photo = load_photo()
    print(f"Shape: {tuple(photo.shape)}")
    print(f"Dtype: {photo.dtype}")
    print(f"Min: {photo.min().item():.4f}")
    print(f"Max: {photo.max().item():.4f}")


if __name__ == "__main__":
    main()
