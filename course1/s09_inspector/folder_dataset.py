from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import v2


IMAGE_SIZE = 64
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


class FolderDataset(Dataset):
    def __init__(self, root, transform=None):
        self.root = Path(root).resolve()
        self.transform = transform
        folders = sorted(path for path in self.root.iterdir() if path.is_dir())
        self.has_labels = bool(folders)
        if self.has_labels:
            self.classes = [folder.name for folder in folders]
        else:
            self.classes = [self.root.name]
            folders = [self.root]
        self.samples = [
            (path, label)
            for label, folder in enumerate(folders)
            for path in sorted(folder.iterdir())
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        self.targets = [label for _, label in self.samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with Image.open(path) as source:
            image = source.convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        return image, label


def load_photo_folder(root):
    transform = v2.Compose(
        [
            v2.Resize((IMAGE_SIZE, IMAGE_SIZE)),
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    return FolderDataset(root, transform=transform)
