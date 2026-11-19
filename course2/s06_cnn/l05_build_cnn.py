import argparse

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
    "lr": 1e-3,
    "epochs": 3,
    "batch_size": 128,
    "model": "CNN(conv16-conv32-linear10)",
}


def conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(),
    )


def check_block() -> None:
    x = torch.zeros(1, 1, 28, 28)
    block = conv_block(1, 16)
    y = block(x)
    print(f"Input shape: {tuple(x.shape)}")
    print(f"conv_block output shape: {tuple(y.shape)}")
    print(f"Conv2d bias is None: {block[0].bias is None}")


def build_cnn() -> nn.Sequential:
    features = nn.Sequential(
        conv_block(1, 16),
        nn.MaxPool2d(2),
        conv_block(16, 32),
        nn.MaxPool2d(2),
    )
    with torch.no_grad():
        flat = features(torch.zeros(1, 1, 28, 28)).numel()
    return nn.Sequential(features, nn.Flatten(), nn.Linear(flat, 10))


def check_shapes() -> None:
    model = build_cnn()
    model.eval()
    print(f"flat: {model[2].in_features}")
    x = torch.zeros(1, 1, 28, 28)
    with torch.no_grad():
        for layer in model[0]:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
        for layer in model[1:]:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
    assert tuple(x.shape) == (1, 10)


def train(quick: bool = False) -> None:
    set_seed(config["seed"])
    device = get_device()
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    train_set = datasets.MNIST(
        root="data", train=True, download=False, transform=transform
    )
    val_set = datasets.MNIST(
        root="data", train=False, download=False, transform=transform
    )
    epochs = config["epochs"]
    if quick:
        train_set = Subset(train_set, range(2048))
        val_set = Subset(val_set, range(512))
        epochs = 1
    train_loader = DataLoader(
        train_set, batch_size=config["batch_size"], shuffle=True
    )
    val_loader = DataLoader(val_set, batch_size=config["batch_size"])
    model = build_cnn().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    history = fit(
        model, train_loader, val_loader, optimizer, classification_step,
        epochs=epochs, device=device,
    )
    print(f"{'epoch':>5} {'train_loss':>12} {'val_loss':>12} {'val_acc':>10}")
    for row in history:
        print(
            f"{row['epoch']:>5} {row['train_loss']:>12.4f} "
            f"{row['val_loss']:>12.4f} {row['val_acc']:>10.4f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    check_block()
    check_shapes()
    train(quick=args.quick)


if __name__ == "__main__":
    main()
