import torch
from torchvision.utils import make_grid, save_image


def save_sample_grid(dataset, per_class, path):
    if per_class < 1:
        raise ValueError("per_class must be positive")

    samples = [[] for _ in dataset.classes]
    targets = getattr(dataset, "targets", None)
    if targets is not None:
        labels = torch.as_tensor(targets, dtype=torch.long)
        for label in range(len(dataset.classes)):
            indices = (labels == label).nonzero(as_tuple=True)[0][:per_class]
            samples[label] = [dataset[index][0] for index in indices.tolist()]
    else:
        for image, label in dataset:
            if len(samples[label]) < per_class:
                samples[label].append(image)
            if all(len(row) == per_class for row in samples):
                break

    template = next((row[0] for row in samples if row), None)
    if template is None:
        raise ValueError("dataset must contain at least one image")

    images = []
    for row in samples:
        images.extend(row)
        images.extend(
            torch.zeros_like(template) for _ in range(per_class - len(row))
        )
    grid = make_grid(images, nrow=per_class, padding=2)
    save_image(grid, path)
    return path
