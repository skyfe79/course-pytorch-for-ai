import torch
from torchvision import datasets
from torchvision.transforms import v2

transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
train_set = datasets.FashionMNIST(
    root="data", train=True, download=False, transform=transform
)

print(len(train_set))
image, label = train_set[0]
print(image.shape, label)
