import copy
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from tqdm import tqdm

from common.run_log import append_log


def fit(
    model, train_loader, val_loader, optimizer, step_fn, *,
    scheduler=None, epochs=1, device="cpu", run_dir=None,
    patience=None, monitor="val_loss", max_grad_norm=None,
    checkpoint_path=None,
):
    start_epoch = 0
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.exists():
            ckpt = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(ckpt["model"])
            optimizer.load_state_dict(ckpt["optimizer"])
            if scheduler is not None:
                scheduler.load_state_dict(ckpt["scheduler"])
            start_epoch = ckpt["epoch"] + 1
            print(f"Resumed from checkpoint after epoch {start_epoch}")
    history = []
    best = float("inf")
    best_epoch = 0
    wait = 0
    best_state = None
    for epoch in range(start_epoch, epochs):
        started_at = time.perf_counter()
        model.train()
        train_loss = 0.0
        train_metrics = {}
        train_count = 0
        bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}")
        for batch in bar:
            loss, metrics = step_fn(model, batch, device)
            optimizer.zero_grad()
            loss.backward()
            if max_grad_norm is not None:
                total = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm,
                )
                metrics["grad_norm"] = total.item()
            optimizer.step()
            if scheduler is not None:
                scheduler.step()

            n = batch[0].shape[0]
            train_loss += loss.item() * n
            for key, value in metrics.items():
                train_metrics[key] = train_metrics.get(key, 0.0) + value * n
            train_count += n
            bar.set_postfix(loss=f"{loss.item():.4f}")

        model.eval()
        val_loss = 0.0
        val_metrics = {}
        val_count = 0
        with torch.inference_mode():
            for batch in val_loader:
                loss, metrics = step_fn(model, batch, device)
                n = batch[0].shape[0]
                val_loss += loss.item() * n
                for key, value in metrics.items():
                    val_metrics[key] = val_metrics.get(key, 0.0) + value * n
                val_count += n

        row = {"epoch": epoch + 1, "train_loss": round(train_loss / train_count, 4)}
        for key, value in train_metrics.items():
            row[f"train_{key}"] = round(value / train_count, 4)
        row["val_loss"] = round(val_loss / val_count, 4)
        for key, value in val_metrics.items():
            row[f"val_{key}"] = round(value / val_count, 4)
        row["seconds"] = round(time.perf_counter() - started_at, 2)
        row["lr"] = float(f"{optimizer.param_groups[0]['lr']:.6g}")
        if run_dir is not None:
            append_log(run_dir, row)
        history.append(row)
        if checkpoint_path is not None:
            checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": (
                        scheduler.state_dict() if scheduler is not None else None
                    ),
                    "epoch": epoch,
                },
                checkpoint_path,
            )
        score = row[monitor]
        if score < best:
            best = score
            best_epoch = epoch + 1
            wait = 0
            if patience is not None:
                best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if patience is not None and wait >= patience:
            print(
                f"early stop at epoch {epoch + 1}: no {monitor} "
                f"improvement for {patience} epochs "
                f"(best epoch {best_epoch}, {monitor} {best:.4f})"
            )
            break
    if patience is not None and best_state is not None:
        model.load_state_dict(best_state)
        print(
            f"restored weights from epoch {best_epoch} ({monitor} {best:.4f})"
        )
    return history


def classification_step(model, batch, device):
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    logits = model(images)
    loss = F.cross_entropy(logits, labels)
    acc = (logits.argmax(dim=1) == labels).float().mean().item()
    return loss, {"acc": acc}
