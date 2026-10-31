import time

import torch
import torch.nn.functional as F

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


def main():
    train_loader, _, _, _, _ = get_loaders()
    devices = [torch.device("cpu")]
    accelerator = get_device()
    if accelerator.type != "cpu":
        devices.append(accelerator)

    for device in devices:
        seconds = time_epoch(train_loader, device)
        print(f"{device}: {seconds:.2f} s/epoch", flush=True)


if __name__ == "__main__":
    main()
