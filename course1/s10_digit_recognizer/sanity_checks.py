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


def overfit_one_batch(model, images, labels, steps=200, lr=1e-3):
    images, labels = images[:32], labels[:32]
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    for step in range(1, steps + 1):
        optimizer.zero_grad()
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        if step == 1 or step % 20 == 0:
            print(f"Overfit step {step:3d}: loss={loss.item():.6f}")

    model.eval()
    with torch.no_grad():
        logits = model(images)
        final_loss = F.cross_entropy(logits, labels).item()
        correct = (logits.argmax(dim=1) == labels).sum().item()
    accuracy = 100 * correct / labels.numel()
    print(f"Final loss: {final_loss:.6f}")
    print(f"Fixed-batch accuracy: {accuracy:.2f}%")
    if final_loss < 0.01 and correct == labels.numel():
        print("One-batch overfit passed: loss < 0.01 and accuracy = 100%.")
    else:
        print(
            "One-batch overfit failed: need loss < 0.01 and accuracy = 100%."
        )
    return final_loss, accuracy


def main():
    set_seed(0)
    train_loader, _, _, _, _ = get_loaders()
    model = build_model()
    images, labels = next(iter(train_loader))
    check_shape(model, images)
    check_initial_loss(model, images, labels)
    overfit_one_batch(model, images, labels)


if __name__ == "__main__":
    main()
