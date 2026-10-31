from pathlib import Path

import torch

from s10_digit_recognizer.data import get_loaders
from s10_digit_recognizer.model import build_model


CHECKPOINT_PATH = Path("checkpoints") / "best.pt"
SAMPLE_COUNT = 2000


def main():
    _, _, test_loader, _, _ = get_loaders()
    model = build_model()
    checkpoint = torch.load(
        CHECKPOINT_PATH, map_location="cpu", weights_only=True
    )
    model.load_state_dict(checkpoint["model"])
    model.eval()

    feature_extractor = model[:-1]
    print(feature_extractor)

    features = []
    labels = []
    sample_count = 0
    with torch.no_grad():
        for images, batch_labels in test_loader:
            features.append(feature_extractor(images))
            labels.append(batch_labels)
            sample_count += images.shape[0]
            if sample_count >= SAMPLE_COUNT:
                break

    feats = torch.cat(features)[:SAMPLE_COUNT]
    labels = torch.cat(labels)[:SAMPLE_COUNT]
    print(f"{feats.shape=}")
    print(f"{labels.shape=}")


if __name__ == "__main__":
    main()
