import torch
from torchvision import datasets
from torchvision.transforms import v2


def load_fashion_mnist(root, train=True):
    transform = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    return datasets.FashionMNIST(
        root=root, train=train, transform=transform, download=True
    )
