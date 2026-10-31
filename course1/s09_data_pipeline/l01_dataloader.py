import time
from statistics import mean

import torch
from torch.utils.data import DataLoader, TensorDataset

from common.device import get_device
from common.seed import set_seed


def make_dataset():
    x = torch.arange(10, dtype=torch.float32).unsqueeze(1)
    y = torch.arange(10)
    return TensorDataset(x, y)


def print_batches(loader):
    for batch_index, (xb, yb) in enumerate(loader):
        print(
            f"batch {batch_index}: xb.shape={tuple(xb.shape)}, "
            f"yb.shape={tuple(yb.shape)}, labels={yb.tolist()}"
        )


def demo_batch_size(dataset):
    loader = DataLoader(dataset, batch_size=4, shuffle=False)
    print(f"shuffle=False, batch_size=4: batches={len(loader)}")
    print_batches(loader)


def demo_shuffle(dataset):
    generator = torch.Generator().manual_seed(0)
    loader = DataLoader(
        dataset, batch_size=4, shuffle=True, generator=generator
    )
    for epoch in range(1, 3):
        print(f"shuffle=True, epoch={epoch}")
        print_batches(loader)


def demo_drop_last(dataset):
    for drop_last in (False, True):
        loader = DataLoader(
            dataset, batch_size=4, shuffle=False, drop_last=drop_last
        )
        print(f"drop_last={drop_last}: batches={len(loader)}")
        print_batches(loader)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_loader(loader, device):
    feature_count = loader.dataset.tensors[0].shape[1]
    w = torch.ones(feature_count, 1, device=device)
    sync(device)
    t0 = time.perf_counter()
    for xb, _ in loader:
        xb = xb.to(device)
        result = (xb @ w).sum()
    sync(device)
    return time.perf_counter() - t0


def compare_num_workers(device):
    x = torch.randn(20_000, 256)
    y = torch.arange(20_000)
    dataset = TensorDataset(x, y)
    print("timing: samples=20000, features=256, batch_size=256")
    print("timing: one epoch = loading + transfer + small operation")
    print("persistent_workers=False: workers restart each epoch")
    for num_workers in (0, 2, 4):
        loader = DataLoader(
            dataset,
            batch_size=256,
            shuffle=False,
            num_workers=num_workers,
            persistent_workers=False,
        )
        times = [time_loader(loader, device) for _ in range(4)]
        print(f"num_workers={num_workers}, batches={len(loader)}")
        print(f"  first (warm-up): {times[0]:.4f} s")
        print(
            f"  next 3: mean={mean(times[1:]):.4f} s, "
            f"min={min(times[1:]):.4f} s"
        )


def main():
    set_seed(0)
    dataset = make_dataset()
    demo_batch_size(dataset)
    print()
    demo_shuffle(dataset)
    print()
    demo_drop_last(dataset)
    print()
    device = get_device()
    compare_num_workers(device)


if __name__ == "__main__":
    main()
