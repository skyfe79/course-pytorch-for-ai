import torch
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from s10_vae.vae_fashion.config import CHECKPOINT_PATH
from s10_vae.vae_fashion.samples import load_model


def load_test_set():
    transform = v2.Compose([
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    return datasets.FashionMNIST(
        root="data", train=False, download=False, transform=transform
    )


def pick_by_class(test_set, class_name):
    class_index = test_set.class_to_idx[class_name]
    indices = torch.where(test_set.targets == class_index)[0]
    index = indices[0].item()
    image, label = test_set[index]
    return image, index


def encode_means(model, images):
    with torch.inference_mode():
        mu, logvar = model.encode(images)
    return mu


def main():
    device = get_device()
    model = load_model(CHECKPOINT_PATH, device)
    test_set = load_test_set()
    name_a, name_b = "Shirt", "Sneaker"
    image_a, index_a = pick_by_class(test_set, name_a)
    image_b, index_b = pick_by_class(test_set, name_b)
    print(f"picked {name_a}: index {index_a}")
    print(f"picked {name_b}: index {index_b}")
    images = torch.stack([image_a, image_b]).to(device)
    means = encode_means(model, images)
    print(f"mu shape: {tuple(means.shape)}")


if __name__ == "__main__":
    main()
