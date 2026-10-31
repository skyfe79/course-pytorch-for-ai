import torch
from torch.utils.data import DataLoader, Dataset

from common.seed import set_seed


class PairDataset(Dataset):
    def __init__(self, x, y):
        if len(x) != len(y):
            raise ValueError(
                f"x and y must have the same length: "
                f"len(x)={len(x)}, len(y)={len(y)}"
            )
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


def make_data():
    x = torch.arange(30, dtype=torch.float32).reshape(10, 3)
    y = torch.arange(10) % 2
    return x, y


def demo_indexing(dataset):
    print(f"len(dataset)={len(dataset)} samples")
    for index in (0, 7):
        x, y = dataset[index]
        print(
            f"sample {index}: x={x.tolist()}, "
            f"x.shape={tuple(x.shape)}, y={y.item()}"
        )


def demo_length_check():
    x, y = make_data()
    try:
        PairDataset(x, y[:-1])
    except ValueError as error:
        print(f"Length check: {error}")


def demo_loader(dataset):
    loader = DataLoader(
        dataset,
        batch_size=4,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )
    print(
        f"len(dataset)={len(dataset)} samples, "
        f"len(loader)={len(loader)} batches"
    )
    for batch_index, (xb, yb) in enumerate(loader):
        print(
            f"batch {batch_index}: xb.shape={tuple(xb.shape)}, "
            f"yb.shape={tuple(yb.shape)}, labels={yb.tolist()}"
        )


def main():
    set_seed(0)
    x, y = make_data()
    dataset = PairDataset(x, y)
    demo_indexing(dataset)
    print()
    demo_length_check()
    print()
    demo_loader(dataset)


if __name__ == "__main__":
    main()
