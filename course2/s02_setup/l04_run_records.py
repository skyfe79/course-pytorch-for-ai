import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
from tqdm import tqdm

from common.device import get_device
from common.plotting import plot_run
from common.run_log import append_log, save_config
from common.seed import set_seed

config = {
    "seed": 0,
    "lr": 0.1,
    "epochs": 3,
    "batch_size": 256,
    "model": "Linear(784, 10)",
}

set_seed(config["seed"])
device = get_device()

transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
train_set = datasets.FashionMNIST(
    root="data", train=True, download=False, transform=transform
)
val_set = datasets.FashionMNIST(
    root="data", train=False, download=False, transform=transform
)
train_loader = DataLoader(train_set, batch_size=config["batch_size"], shuffle=True)
val_loader = DataLoader(val_set, batch_size=config["batch_size"])

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 10)).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"])
criterion = nn.CrossEntropyLoss()
epochs = config["epochs"]

run_dir = Path("runs") / "fashion_linear"
if run_dir.exists():
    shutil.rmtree(run_dir)
save_config(run_dir, config)

for epoch in range(epochs):
    model.train()
    train_loss = 0.0
    bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}")
    for images, labels in bar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        train_loss += loss.item() * labels.size(0)
        bar.set_postfix(loss=f"{loss.item():.4f}")

    model.eval()
    val_loss = 0.0
    val_correct = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            logits = model(images)
            val_loss += criterion(logits, labels).item() * labels.size(0)
            val_correct += (logits.argmax(dim=1) == labels).sum().item()

    append_log(
        run_dir,
        {
            "epoch": epoch + 1,
            "train_loss": round(train_loss / len(train_set), 4),
            "val_loss": round(val_loss / len(val_set), 4),
            "val_acc": round(val_correct / len(val_set), 4),
        },
    )

print(run_dir)
print((run_dir / "config.json").read_text())
print((run_dir / "log.csv").read_text())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_run(run_dir, ax=axes[0])
plot_run(run_dir, keys=("val_acc",), ax=axes[1])
fig.tight_layout()
output_path = Path("outputs") / "s02_setup" / "run_curves.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path)
plt.close(fig)
print(output_path)
