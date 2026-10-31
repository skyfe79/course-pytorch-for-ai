from pathlib import Path
import sys

import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2


DEFAULT_PHOTO = Path("assets") / "digits" / "digit_3.jpg"
to_tensor = v2.Compose([
    v2.ToImage(),
    v2.ToDtype(torch.float32, scale=True),
])


def load_gray_inverted(path):
    img = Image.open(path).convert("L")
    return ImageOps.invert(img)


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PHOTO
    img = to_tensor(load_gray_inverted(path))
    print(f"shape: {tuple(img.shape)}")
    print(f"dtype: {img.dtype}")
    print(f"min: {img.min().item():.4f}")
    print(f"max: {img.max().item():.4f}")


if __name__ == "__main__":
    main()
