import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from common.plotting import plot_run, save_figure
from common.seed import set_seed
from common.train_loop import classification_step, fit
from s05_trainability.net_doctor.fixes import CONFIGS, build_model
from s05_trainability.net_doctor.histograms import (
    compare_runs,
    plot_layer_histograms,
)
from s05_trainability.net_doctor.hooks import (
    ActivationGradRecorder,
    named_blocks,
)


def diagnose_batch(model, batch, device):
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    with ActivationGradRecorder(named_blocks(model)) as recorder:
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
    model.zero_grad()
    return recorder.activations, recorder.gradients


def run(config_name, device):
    config = CONFIGS[config_name]
    set_seed(0)
    transform = v2.Compose([
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
    ])
    train_set = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    val_set = datasets.FashionMNIST(
        root="data", train=False, download=False, transform=transform
    )
    generator = torch.Generator().manual_seed(0)
    train_loader = DataLoader(
        train_set, batch_size=128, shuffle=True, generator=generator,
    )
    val_loader = DataLoader(val_set, batch_size=512)
    model = build_model(config).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run_dir = Path("runs/net_doctor") / config.name
    if run_dir.exists():
        shutil.rmtree(run_dir)
    out_dir = Path("outputs/net_doctor") / config.name

    batch = next(iter(train_loader))
    activations, gradients = diagnose_batch(model, batch, device)
    print(plot_layer_histograms(
        activations, "Before training: activations",
        out_dir / "before_activations.png",
    ))
    print(plot_layer_histograms(
        gradients, "Before training: gradients",
        out_dir / "before_gradients.png",
    ))

    history = fit(
        model, train_loader, val_loader, optimizer, classification_step,
        epochs=3, device=device, run_dir=run_dir,
        max_grad_norm=config.clip_max_norm,
    )
    for row in history:
        line = (
            f"[{config.name}] epoch {row['epoch']}"
            f"  train_loss {row['train_loss']:.4f}"
            f"  val_loss {row['val_loss']:.4f}"
            f"  val_acc {row['val_acc']:.4f}"
        )
        if "train_grad_norm" in row:
            line += f"  grad_norm {row['train_grad_norm']:.4e}"
        print(line)

    activations, gradients = diagnose_batch(model, batch, device)
    print(plot_layer_histograms(
        activations, "After training: activations",
        out_dir / "after_activations.png",
    ))
    print(plot_layer_histograms(
        gradients, "After training: gradients",
        out_dir / "after_gradients.png",
    ))
    ax = plot_run(run_dir, keys=("train_loss", "val_loss"))
    print(save_figure(ax.figure, out_dir / "loss_curve.png"))


def main():
    names = sys.argv[1:] or ["baseline"]
    unknown = [name for name in names if name not in CONFIGS]
    if unknown:
        print(f"Unknown configurations: {', '.join(unknown)}")
        print(f"Valid configurations: {', '.join(CONFIGS)}")
        sys.exit(2)
    device = get_device()
    for name in names:
        run(name, device)
    print(compare_runs(
        list(CONFIGS), Path("outputs/net_doctor/compare_loss.png"),
    ))


if __name__ == "__main__":
    main()
