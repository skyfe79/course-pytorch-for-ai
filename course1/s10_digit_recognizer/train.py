import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s10_digit_recognizer.data import get_loaders
from s10_digit_recognizer.model import build_model


EPOCHS = 5


def evaluate_accuracy(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            correct += (logits.argmax(dim=1) == y).sum().item()
            total += y.size(0)
    model.train()
    return correct / total


def main():
    set_seed(0)
    device = get_device()
    train_loader, val_loader, _, _, _ = get_loaders()
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        total = 0

        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            batch_size = y.size(0)
            total_loss += loss.item() * batch_size
            total += batch_size

        train_loss = total_loss / total
        val_acc = evaluate_accuracy(model, val_loader, device)
        print(
            f"Epoch {epoch}/{EPOCHS}: train_loss={train_loss:.4f}, "
            f"val_acc={val_acc:.2%}"
        )


if __name__ == "__main__":
    main()
