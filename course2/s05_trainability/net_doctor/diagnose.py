import shutil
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
from s05_trainability.net_doctor.histograms import plot_layer_histograms
from s05_trainability.net_doctor.hooks import (
    ActivationGradRecorder,
    named_blocks,
)
from s05_trainability.net_doctor.model import DeepSigmoidMLP


def diagnose_batch(model, batch, device):
    images, labels = batch
    images, labels = images.to(device), labels.to(device)
    with ActivationGradRecorder(named_blocks(model)) as recorder:
        logits = model(images)
        loss = F.cross_entropy(logits, labels)
        loss.backward()
    model.zero_grad()
    return recorder.activations, recorder.gradients


def main():
    set_seed(0)
    device = get_device()
    transform = v2.Compose([
        v2.ToImage(), v2.ToDtype(torch.float32, scale=True),
    ])
    train_set = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    val_set = datasets.FashionMNIST(
        root="data", train=False, download=False, transform=transform
    )
    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=512)
    model = DeepSigmoidMLP().to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    run_dir = Path("runs/net_doctor")
    if run_dir.exists():
        shutil.rmtree(run_dir)
    out_dir = Path("outputs/net_doctor")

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
    )
    for row in history:
        print(
            f"epoch {row['epoch']}  train_loss {row['train_loss']:.4f}"
            f"  val_loss {row['val_loss']:.4f}"
            f"  val_acc {row['val_acc']:.4f}"
        )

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


if __name__ == "__main__":
    main()
