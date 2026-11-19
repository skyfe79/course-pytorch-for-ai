import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import plot_run
from common.run_log import save_config
from common.seed import set_seed
from common.train_loop import classification_step, fit

config = {
    "seed": 0,
    "lr": 0.1,
    "epochs": 5,
    "batch_size": 256,
    "model": "MLP(784-256-10)",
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

model = nn.Sequential(
    nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)
).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=config["lr"])

run_dir = Path("runs") / "fashion_mlp"
if run_dir.exists():
    shutil.rmtree(run_dir)
save_config(run_dir, config)

history = fit(
    model, train_loader, val_loader, optimizer, classification_step,
    epochs=config["epochs"], device=device, run_dir=run_dir,
)

print(run_dir)
print((run_dir / "log.csv").read_text())

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
plot_run(run_dir, ax=axes[0])
plot_run(run_dir, keys=("train_acc", "val_acc"), ax=axes[1])
fig.tight_layout()
output_path = Path("outputs") / "s02_setup" / "fit_curves.png"
output_path.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(output_path)
plt.close(fig)
print(output_path)
