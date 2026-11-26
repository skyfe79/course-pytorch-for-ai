import torch
from torch.utils.data import DataLoader

from common.device import get_device
from common.seed import set_seed
from s04_sentiment.nsmc_sentiment.data import (
    TOKENIZER,
    NSMCDataset,
    collate_fn,
    load_rows,
)
from s04_sentiment.nsmc_sentiment.models import load_classifier


@torch.inference_mode()
def accuracy(model, loader, device):
    correct = 0
    total = 0
    for ids, mask, lengths, labels in loader:
        ids = ids.to(device)
        mask = mask.to(device)
        labels = labels.to(device)
        logits = model(ids, mask, lengths)
        correct += ((logits > 0) == labels.bool()).sum().item()
        total += labels.numel()
    return correct / total


def main():
    set_seed(0)
    device = get_device()
    dataset = NSMCDataset(load_rows("test"), TOKENIZER)
    loader = DataLoader(
        dataset, batch_size=256, shuffle=False, collate_fn=collate_fn,
    )
    print(f"test rows: {len(dataset)}")
    positive_fraction = sum(dataset.labels) / len(dataset)
    print(f"test positive-label fraction: {positive_fraction:.4f}")
    print(f"{'model':5}  test_acc")
    for name in ("bag", "gru", "lstm"):
        model = load_classifier(name, device)
        test_acc = accuracy(model, loader, device)
        print(f"{name:5}  {test_acc:.4f}")


if __name__ == "__main__":
    main()
