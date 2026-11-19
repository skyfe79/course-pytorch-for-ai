import torch
from torch import nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed
from common.train_loop import classification_step, fit

config = {
    "seed": 0,
    "width_train_size": 1000,
    "val_size": 2000,
    "batch_size": 128,
    "epochs": 60,
    "lr": 0.003,
    "optimizer": "Adam",
    "widths": [2, 8, 32, 128, 512],
}


def make_model(hidden):
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 10),
    )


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
    val_subset = Subset(train_set, indices[:val_end])
    train_pool = Subset(train_set, indices[val_end:])
    return train_pool, val_subset


def train_once(model_width, train_subset, val_loader, device):
    set_seed(config["seed"])
    model = make_model(model_width).to(device)
    train_loader = DataLoader(
        train_subset,
        batch_size=config["batch_size"],
        shuffle=True,
        generator=torch.Generator().manual_seed(config["seed"]),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    history = fit(
        model,
        train_loader,
        val_loader,
        optimizer,
        classification_step,
        epochs=config["epochs"],
        device=device,
        run_dir=None,
    )
    return history[-1]


def run_width_sweep(train_pool, val_loader, device):
    train_subset = Subset(train_pool, range(config["width_train_size"]))
    results = []
    for width in config["widths"]:
        row = train_once(width, train_subset, val_loader, device)
        results.append({
            "width": width,
            "train_loss": row["train_loss"],
            "val_loss": row["val_loss"],
            "gap": row["val_loss"] - row["train_loss"],
        })
    return results


def print_table(results, column):
    print(f"{column:>10} {'train':>8} {'val':>8} {'gap':>8}")
    for row in results:
        print(
            f"{row[column]:>10} {row['train_loss']:>8.4f} "
            f"{row['val_loss']:>8.4f} {row['gap']:>8.4f}"
        )


def main():
    device = get_device()
    train_pool, val_subset = load_splits()
    val_loader = DataLoader(val_subset, batch_size=config["batch_size"])
    width_results = run_width_sweep(train_pool, val_loader, device)
    print_table(width_results, "width")


if __name__ == "__main__":
    main()
