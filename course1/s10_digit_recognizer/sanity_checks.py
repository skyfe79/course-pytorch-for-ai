import math

import torch
import torch.nn.functional as F

from common.seed import set_seed
from s10_digit_recognizer.data import get_loaders
from s10_digit_recognizer.model import build_model


def check_shape(model, images):
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == (images.shape[0], 10), (
        f"logits shape: expected {(images.shape[0], 10)}, "
        f"got {tuple(logits.shape)}"
    )
    print(f"Input batch shape: {tuple(images.shape)}")
    print(f"Logits shape: {tuple(logits.shape)}")
    print("Shape test passed.")


def check_initial_loss(model, images, labels):
    with torch.no_grad():
        logits = model(images)
        loss = F.cross_entropy(logits, labels).item()
    expected = math.log(10)
    print(f"Initial loss: {loss:.4f}, ln(10): {expected:.4f}")
    if abs(loss - expected) <= 0.5:
        print("OK: Initial loss is close to ln(10).")
    else:
        print("WARNING: Initial loss is far from ln(10).")
    return loss


def main():
    set_seed(0)
    train_loader, _, _, _, _ = get_loaders()
    model = build_model()
    images, labels = next(iter(train_loader))
    check_shape(model, images)
    check_initial_loss(model, images, labels)


if __name__ == "__main__":
    main()
