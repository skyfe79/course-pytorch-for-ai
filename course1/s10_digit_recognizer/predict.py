from pathlib import Path
import sys

import torch
from PIL import Image, ImageOps
from torchvision.transforms import v2

from s10_digit_recognizer.data import get_loaders
from s10_digit_recognizer.model import load_checkpoint


CHECKPOINT_PATH = Path("checkpoints") / "best.pt"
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


def fit_to_28(img, box=20):
    h, w = img.shape[1:]
    scale = box / max(h, w)
    new_h = max(1, round(h * scale))
    new_w = max(1, round(w * scale))
    resized = v2.Resize([new_h, new_w], antialias=True)(img)
    left = (28 - new_w) // 2
    top = (28 - new_h) // 2
    right = 28 - new_w - left
    bottom = 28 - new_h - top
    return v2.Pad([left, top, right, bottom], fill=0)(resized)


def preprocess(path, mean, std):
    img = to_tensor(load_gray_inverted(path))
    img = crop_to_ink(img)
    img = fit_to_28(img)
    return v2.Normalize(mean=[mean], std=[std])(img)


def predict(model, tensor):
    model.eval()
    with torch.no_grad():
        logits = model(tensor.unsqueeze(0))
    probs = torch.softmax(logits, dim=1)[0]
    return probs.argmax().item(), probs


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_PHOTO
    *_, mean, std = get_loaders()
    img = preprocess(path, mean, std)
    model = load_checkpoint(CHECKPOINT_PATH)
    print(f"input batch shape: {tuple(img.unsqueeze(0).shape)}")
    pred, probs = predict(model, img)
    print(f"predicted digit: {pred}")
    for digit, prob in enumerate(probs):
        print(f"  {digit}: {prob.item():.4f}")
    print(f"sum of probabilities: {probs.sum().item():.4f}")


if __name__ == "__main__":
    main()
