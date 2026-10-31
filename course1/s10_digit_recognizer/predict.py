from pathlib import Path
import sys

import matplotlib.pyplot as plt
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


def show_prediction(tensor, pred, probs, path):
    fig, (ax_img, ax_bar) = plt.subplots(1, 2, figsize=(8, 4))
    ax_img.imshow(tensor[0], cmap="gray")
    ax_img.set_title("Model input (28x28)")
    ax_img.axis("off")

    bars = ax_bar.bar(range(10), probs)
    bars[pred].set_color("tab:orange")
    ax_bar.set_xticks(range(10))
    ax_bar.set_ylim(0, 1)
    ax_bar.set_xlabel("digit")
    ax_bar.set_ylabel("probability")
    ax_bar.set_title(f"Prediction: {pred}")
    fig.tight_layout()

    out = Path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    output_path = out / f"prediction_{path.stem}.png"
    fig.savefig(output_path)
    print(f"saved {output_path}")
    plt.show()
    plt.close(fig)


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
    show_prediction(img, pred, probs, path)


if __name__ == "__main__":
    main()
