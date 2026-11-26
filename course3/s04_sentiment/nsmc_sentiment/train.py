import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from common.train_loop import fit
from s04_sentiment.nsmc_sentiment.data import PAD_ID, make_loaders
from s04_sentiment.nsmc_sentiment.models import BagOfEmbeddings


def classification_step_fn(model, batch, device):
    ids, mask, lengths, labels = batch
    ids = ids.to(device)
    mask = mask.to(device)
    labels = labels.to(device)
    logits = model(ids, mask, lengths)
    loss = F.binary_cross_entropy_with_logits(logits, labels.float())
    acc = ((logits > 0) == labels.bool()).float().mean().item()
    return loss, {"acc": acc}


def main():
    set_seed(0)
    device = get_device()
    train_loader, val_loader, tokenizer = make_loaders(batch_size=128)
    model = BagOfEmbeddings(len(tokenizer), 64, PAD_ID).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
    history = fit(
        model, train_loader, val_loader, optimizer, classification_step_fn,
        epochs=5, device=device,
    )
    print("epoch  train_loss  train_acc  val_loss  val_acc")
    for row in history:
        print(
            f"{row['epoch']:5d}  {row['train_loss']:10.4f}  "
            f"{row['train_acc']:9.4f}  {row['val_loss']:8.4f}  "
            f"{row['val_acc']:7.4f}"
        )
    labels = val_loader.dataset.labels
    positive_fraction = sum(labels) / len(labels)
    print(f"val positive fraction (chance reference): {positive_fraction:.4f}")
    best = max(history, key=lambda row: row["val_acc"])
    print(f"best val acc (epoch {best['epoch']}): {best['val_acc']:.4f}")


if __name__ == "__main__":
    main()
