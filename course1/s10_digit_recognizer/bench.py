import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from common.device import get_device
from common.seed import set_seed
from s10_digit_recognizer.data import get_loaders
from s10_digit_recognizer.model import build_model


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def train_epoch(model, loader, optimizer, device):
    model.train()
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def time_epoch(loader, device):
    set_seed(0)
    model = build_model().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    train_epoch(model, loader, optimizer, device)
    sync(device)
    t0 = time.perf_counter()
    train_epoch(model, loader, optimizer, device)
    sync(device)
    return time.perf_counter() - t0


def sweep(dataset, device):
    print(
        f"{'batch_size':>12} {'num_workers':>12} "
        f"{'steps':>8} {'seconds':>10}",
        flush=True,
    )
    results = []
    for batch_size in (64, 256, 1024):
        for num_workers in (0, 2, 4):
            loader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
            )
            seconds = time_epoch(loader, device)
            results.append((seconds, batch_size, num_workers))
            print(
                f"{batch_size:>12} {num_workers:>12} "
                f"{len(loader):>8} {seconds:>10.2f}",
                flush=True,
            )
    return min(results)


def main():
    train_loader, _, _, _, _ = get_loaders()
    devices = [torch.device("cpu")]
    accelerator = get_device()
    if accelerator.type != "cpu":
        devices.append(accelerator)

    for device in devices:
        seconds = time_epoch(train_loader, device)
        print(f"{device}: {seconds:.2f} s/epoch", flush=True)

    print()
    sweep_device = devices[-1]
    print(f"sweep device: {sweep_device}", flush=True)
    seconds, batch_size, num_workers = sweep(
        train_loader.dataset, sweep_device
    )
    print(
        f"fastest: batch_size={batch_size}, "
        f"num_workers={num_workers}, {seconds:.2f} s"
    )


if __name__ == "__main__":
    main()
