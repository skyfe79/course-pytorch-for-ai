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


def crop_to_ink(img, threshold=0.5):
    mask = img > threshold
    rows, cols = torch.where(mask[0])
    top, bottom = rows.min(), rows.max()
    left, right = cols.min(), cols.max()
    return (img * mask)[:, top:bottom + 1, left:right + 1]


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PHOTO
    img = to_tensor(load_gray_inverted(path))
    print(f"shape before crop: {tuple(img.shape)}")
    for threshold in (0.2, 0.5):
        cropped = crop_to_ink(img, threshold=threshold)
        print(f"threshold {threshold:.1f} shape: {tuple(cropped.shape)}")
    img = crop_to_ink(img, threshold=0.5)


if __name__ == "__main__":
    main()
