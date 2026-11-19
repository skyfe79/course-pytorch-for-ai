import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2
from tqdm import tqdm

from common.device import get_device
from common.seed import set_seed

set_seed(0)
device = get_device()

transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
train_set = datasets.FashionMNIST(
    root="data", train=True, download=False, transform=transform
)
train_loader = DataLoader(train_set, batch_size=256, shuffle=True)

model = nn.Sequential(nn.Flatten(), nn.Linear(784, 10)).to(device)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
criterion = nn.CrossEntropyLoss()
epochs = 2

for epoch in range(epochs):
    bar = tqdm(train_loader, desc=f"epoch {epoch + 1}/{epochs}")
    for images, labels in bar:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        loss = criterion(model(images), labels)
        loss.backward()
        optimizer.step()
        bar.set_postfix(loss=f"{loss.item():.4f}")
