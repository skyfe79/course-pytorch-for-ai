from pathlib import Path

import torch

from s10_digit_recognizer.data import get_loaders
from s10_digit_recognizer.model import build_model


CHECKPOINT_PATH = Path("checkpoints") / "best.pt"


def confusion_matrix(preds, targets, num_classes=10):
    index = targets * num_classes + preds
    counts = torch.bincount(index, minlength=num_classes * num_classes)
    return counts.reshape(num_classes, num_classes)


def main():
    _, _, test_loader, _, _ = get_loaders()
    model = build_model()
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    print(
        f"Loaded checkpoint: epoch {checkpoint['epoch']}, "
        f"validation accuracy: {checkpoint['val_acc']:.2%}"
    )

    model.eval()
    predictions = []
    labels = []
    with torch.no_grad():
        for images, batch_targets in test_loader:
            logits = model(images)
            predictions.append(logits.argmax(dim=1))
            labels.append(batch_targets)

    preds = torch.cat(predictions)
    targets = torch.cat(labels)
    accuracy = (preds == targets).float().mean().item()
    print(f"Test accuracy: {accuracy:.2%} ({targets.numel()} images)")

    cm = confusion_matrix(preds, targets)
    assert torch.equal(
        cm.sum(dim=1), torch.bincount(targets, minlength=10)
    ), "Confusion matrix row sums must match per-digit test image counts."
    print("Row sums match the per-digit test image counts.")
    print(cm)


if __name__ == "__main__":
    main()
