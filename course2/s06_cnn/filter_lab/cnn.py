from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.seed import set_seed
from common.train_loop import classification_step, fit


CHECKPOINT_PATH = Path("checkpoints/filter_lab/small_cnn.pt")

config = {
    "seed": 0,
    "lr": 1e-3,
    "epochs": 3,
    "batch_size": 128,
}


class SmallCNN(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(16 * 7 * 7, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)
        x = self.flatten(x)
        return self.fc(x)


def load_mnist(train: bool) -> datasets.MNIST:
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    return datasets.MNIST(
        root="data", train=train, download=False, transform=transform
    )


def load_model(path: Path = CHECKPOINT_PATH) -> SmallCNN:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}. "
            "Run uv run python -m s06_cnn.filter_lab.cnn first."
        )
    model = SmallCNN()
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    model.eval()
    return model


def main() -> None:
    set_seed(config["seed"])
    device = get_device()
    train_loader = DataLoader(
        load_mnist(train=True), batch_size=config["batch_size"], shuffle=True
    )
    val_loader = DataLoader(
        load_mnist(train=False), batch_size=config["batch_size"]
    )
    model = SmallCNN().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    history = fit(
        model, train_loader, val_loader, optimizer, classification_step,
        epochs=config["epochs"], device=device,
    )
    print(f"{'epoch':>5} {'train_loss':>12} {'val_loss':>12} {'val_acc':>10}")
    for row in history:
        print(
            f"{row['epoch']:>5} {row['train_loss']:>12.4f} "
            f"{row['val_loss']:>12.4f} {row['val_acc']:>10.4f}"
        )

    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), CHECKPOINT_PATH)
    print(f"Saved: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
