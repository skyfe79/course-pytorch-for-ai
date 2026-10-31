import torch
from torch.utils.data import DataLoader, TensorDataset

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


def main():
    set_seed(0)
    dataset = make_dataset()
    demo_batch_size(dataset)
    print()
    demo_shuffle(dataset)
    print()
    demo_drop_last(dataset)


if __name__ == "__main__":
    main()
