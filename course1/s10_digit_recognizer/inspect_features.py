from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.linalg_tools import pca_fit, pca_project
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

    feats = feats.to(torch.float64)
    mean, components, explained = pca_fit(feats, 2)
    Z = pca_project(feats, mean, components)
    explained_ratio = (explained / explained.sum())[:2]
    print(f"{Z.shape=}")
    print(f"{explained_ratio=}")
    print(f"{explained_ratio.sum()=}")

    fig, ax = plt.subplots(figsize=(7, 6))
    for digit in range(10):
        mask = labels == digit
        ax.scatter(Z[mask, 0], Z[mask, 1], s=4, label=str(digit))
    ax.legend(markerscale=3, title="digit")
    ax.set_xlabel("PC 1")
    ax.set_ylabel("PC 2")
    ax.set_title("Hidden features (64-d) projected to 2-D")
    fig.tight_layout()

    out = Path("outputs")
    out.mkdir(parents=True, exist_ok=True)
    path = out / "hidden_features_pca.png"
    fig.savefig(path)
    print(f"saved {path}")
    plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
