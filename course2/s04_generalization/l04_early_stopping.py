import copy
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import save_figure
from common.run_log import save_config
from common.seed import set_seed
from common.train_loop import classification_step, fit

config = {
    "seed": 0,
    "train_size": 1000,
    "val_size": 2000,
    "batch_size": 128,
    "epochs": 60,
    "lr": 0.003,
    "optimizer": "Adam",
    "hidden": 512,
    "dropout": 0.5,
    "patience": 5,
    "patience_values": [2, 5, 10],
}


def show_reference_vs_copy():
    set_seed(config["seed"])
    layer = nn.Linear(2, 1)
    ref = layer.state_dict()
    snapshot = copy.deepcopy(layer.state_dict())
    with torch.no_grad():
        layer.weight.add_(1.0)
    print(f"current weight: {layer.weight.detach()}")
    print(f"ref weight: {ref['weight']}")
    print(f"snapshot weight: {snapshot['weight']}")


def make_model(hidden, p):
    layers = [
        nn.Flatten(),
        nn.Linear(784, hidden),
        nn.ReLU(),
    ]
    if p > 0:
        layers.append(nn.Dropout(p))
    layers.append(nn.Linear(hidden, 10))
    return nn.Sequential(*layers)


def load_splits():
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    train_set = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    generator = torch.Generator().manual_seed(config["seed"])
    indices = torch.randperm(len(train_set), generator=generator).tolist()
    val_end = config["val_size"]
    train_end = val_end + config["train_size"]
    val_subset = Subset(train_set, indices[:val_end])
    train_subset = Subset(train_set, indices[val_end:train_end])
    return train_subset, val_subset


def eval_loss(model, loader, device):
    model.eval()
    total_loss = 0.0
    count = 0
    with torch.inference_mode():
        for batch in loader:
            loss, _ = classification_step(model, batch, device)
            n = batch[0].shape[0]
            total_loss += loss.item() * n
            count += n
    return total_loss / count


def print_history(history):
    print(f"\n{'epoch':>5} {'train_loss':>10} {'val_loss':>10}")
    for row in history:
        print(
            f"{row['epoch']:>5} {row['train_loss']:>10.4f} "
            f"{row['val_loss']:>10.4f}"
        )


def run_early_stop():
    device = get_device()
    train_subset, val_subset = load_splits()
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"])
    set_seed(config["seed"])
    model = make_model(config["hidden"], config["dropout"]).to(device)
    train_loader = DataLoader(
        train_subset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    run_dir = Path("runs") / "s04_early_stop"
    if run_dir.exists():
        shutil.rmtree(run_dir)
    save_config(run_dir, config)

    history = fit(
        model,
        train_loader,
        val_loader,
        optimizer,
        classification_step,
        epochs=config["epochs"],
        device=device,
        run_dir=run_dir,
        patience=config["patience"],
    )
    print_history(history)
    print(f"epochs run: {len(history)} / {config['epochs']}")
    best_row = min(history, key=lambda row: row["val_loss"])
    print(f"last-epoch val_loss before restore: {history[-1]['val_loss']:.4f}")
    print(
        f"best recorded val_loss: {best_row['val_loss']:.4f} "
        f"at epoch {best_row['epoch']}"
    )
    restored_loss = eval_loss(model, val_loader, device)
    print(f"restored model val_loss: {restored_loss:.4f}")


def compare_patience():
    device = get_device()
    train_subset, val_subset = load_splits()
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"])
    results = []
    reference_history = None
    for patience in [*config["patience_values"], None]:
        set_seed(config["seed"])
        model = make_model(config["hidden"], config["dropout"]).to(device)
        train_loader = DataLoader(
            train_subset,
            batch_size=config["batch_size"],
            shuffle=True,
            generator=torch.Generator().manual_seed(config["seed"]),
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
        name = "none" if patience is None else str(patience)
        run_dir = Path("runs") / f"s04_patience_{name}"
        if run_dir.exists():
            shutil.rmtree(run_dir)
        save_config(run_dir, {**config, "patience": patience})

        print(f"\npatience={name}")
        history = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            classification_step,
            epochs=config["epochs"],
            device=device,
            run_dir=run_dir,
            patience=patience,
        )
        best_row = min(history, key=lambda row: row["val_loss"])
        results.append({
            "patience": name,
            "stop_epoch": len(history),
            "best_epoch": best_row["epoch"],
            "best_val_loss": best_row["val_loss"],
            "restored_val_loss": eval_loss(model, val_loader, device),
        })
        if patience is None:
            reference_history = history

    print("\npatience comparison")
    print(
        f"{'patience':>8} {'stop_epoch':>10} {'best_epoch':>10} "
        f"{'best_val_loss':>13} {'restored_val_loss':>17}"
    )
    for row in results:
        print(
            f"{row['patience']:>8} {row['stop_epoch']:>10} "
            f"{row['best_epoch']:>10} {row['best_val_loss']:>13.4f} "
            f"{row['restored_val_loss']:>17.4f}"
        )

    fig, ax = plt.subplots(figsize=(10, 5))
    epochs = [row["epoch"] for row in reference_history]
    for key in ("train_loss", "val_loss"):
        ax.plot(
            epochs,
            [row[key] for row in reference_history],
            label=key,
        )
    best_row = min(reference_history, key=lambda row: row["val_loss"])
    ax.scatter(
        best_row["epoch"],
        best_row["val_loss"],
        color="black",
        marker="*",
        s=140,
        zorder=5,
        label=f"best val_loss (epoch {best_row['epoch']})",
    )
    for index, row in enumerate(results[:-1]):
        ax.axvline(
            row["stop_epoch"],
            color=f"C{index + 2}",
            linestyle="--",
            label=f"patience={row['patience']}",
        )
    ax.set_xlabel("epoch")
    ax.set_ylabel("loss")
    ax.set_title("Early stopping on the full training curve")
    ax.legend()
    fig.tight_layout()
    output_path = save_figure(
        fig, Path("outputs") / "s04_generalization" / "early_stopping.png"
    )
    print(output_path)


def main():
    show_reference_vs_copy()
    run_early_stop()
    compare_patience()


if __name__ == "__main__":
    main()
