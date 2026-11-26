from pathlib import Path

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from common.train_loop import fit
from s04_sentiment.nsmc_sentiment.data import PAD_ID, make_loaders
from s04_sentiment.nsmc_sentiment.models import (
    BagOfEmbeddings,
    GRUClassifier,
    LSTMClassifier,
)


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
    checkpoint_dir = Path("checkpoints/s04_sentiment/nsmc_sentiment")
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    for name, classifier in (
        ("bag", BagOfEmbeddings),
        ("gru", GRUClassifier),
        ("lstm", LSTMClassifier),
    ):
        config = {"vocab_size": len(tokenizer), "d": 64, "pad_id": PAD_ID}
        if name != "bag":
            config["hidden_size"] = 128
        set_seed(0)
        model = classifier(**config).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=2e-3)
        print(f"\n{name}")
        history = fit(
            model, train_loader, val_loader, optimizer,
            classification_step_fn, epochs=10, device=device,
            max_grad_norm=1.0, patience=2, monitor="val_loss",
        )
        print(
            "epoch  train_loss  train_acc  train_grad_norm  val_loss  val_acc"
        )
        for row in history:
            print(
                f"{row['epoch']:5d}  {row['train_loss']:10.4f}  "
                f"{row['train_acc']:9.4f}  {row['train_grad_norm']:15.4f}  "
                f"{row['val_loss']:8.4f}  {row['val_acc']:7.4f}"
            )
        torch.save(
            {"model": model.state_dict(), "config": config},
            checkpoint_dir / f"{name}_best.pt",
        )
        best = min(history, key=lambda row: row["val_loss"])
        summaries.append((name, best))
    for name, best in summaries:
        print(
            f"{name}: best epoch {best['epoch']}, "
            f"val_acc {best['val_acc']:.4f}, "
            f"val_loss {best['val_loss']:.4f}"
        )


if __name__ == "__main__":
    main()
