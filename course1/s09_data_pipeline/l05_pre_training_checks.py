import math

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from common.seed import set_seed


DATA_ROOT = "data"
BATCH_SIZE = 64
NUM_CLASSES = 10


def make_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(28 * 28, 128),
        nn.ReLU(),
        nn.Linear(128, NUM_CLASSES),
    )


def check_shapes(model, loader):
    expected_images_shape = (BATCH_SIZE, 1, 28, 28)
    expected_logits_shape = (BATCH_SIZE, NUM_CLASSES)
    expected_labels_shape = (BATCH_SIZE,)
    expected_labels_dtype = torch.int64

    images, labels = next(iter(loader))
    assert images.shape == expected_images_shape, (
        f"images shape: expected {expected_images_shape}, "
        f"got {tuple(images.shape)}"
    )
    with torch.no_grad():
        logits = model(images)
    assert logits.shape == expected_logits_shape, (
        f"logits shape: expected {expected_logits_shape}, "
        f"got {tuple(logits.shape)}"
    )
    assert labels.shape == expected_labels_shape, (
        f"labels shape: expected {expected_labels_shape}, "
        f"got {tuple(labels.shape)}"
    )
    assert labels.dtype == expected_labels_dtype, (
        f"labels dtype: expected {expected_labels_dtype}, got {labels.dtype}"
    )

    print(f"images shape={tuple(images.shape)}")
    print(f"logits shape={tuple(logits.shape)}")
    print(f"labels shape={tuple(labels.shape)}, dtype={labels.dtype}")
    print("Shape test passed.")
    return images, labels


def check_initial_loss(model, images, labels):
    criterion = nn.CrossEntropyLoss()
    with torch.no_grad():
        loss = criterion(model(images), labels).item()
    expected = math.log(NUM_CLASSES)
    print(f"Initial loss={loss:.4f}, ln(C)={expected:.4f}")
    if abs(loss - expected) > 0.5:
        print("WARNING: Initial loss is far from ln(C).")
    else:
        print("OK: Initial loss is close to ln(C).")
    return loss


def main():
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    dataset = datasets.FashionMNIST(
        root=DATA_ROOT, train=True, download=True, transform=transform
    )
    loader = DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )
    set_seed(0)
    model = make_model()
    images, labels = check_shapes(model, loader)

    try:
        check_shapes(model, [(images.squeeze(1), labels)])
    except AssertionError as error:
        print(f"Deliberate shape failure caught: {error}")

    check_initial_loss(model, images, labels)


if __name__ == "__main__":
    main()
