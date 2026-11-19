import torch
from torchvision import datasets
from torchvision.transforms import v2

from common.device import get_device
from s10_vae.vae_fashion.config import CHECKPOINT_PATH
from s10_vae.vae_fashion.samples import OUTPUT_DIR, load_model, save_grid


STEPS = 10
CLASS_PAIRS = [("Shirt", "Sneaker"), ("T-shirt/top", "Trouser")]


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


def interpolate_latents(mu_a, mu_b, steps):
    t = torch.linspace(0, 1, steps, device=mu_a.device).unsqueeze(1)
    return (1 - t) * mu_a + t * mu_b


def decode_images(model, z):
    with torch.inference_mode():
        return torch.sigmoid(model.decode(z))


def save_interpolation_row(originals, decoded, path):
    row = torch.cat([originals[:1], decoded, originals[1:2]], dim=0)
    return save_grid([row], path)


def main():
    device = get_device()
    model = load_model(CHECKPOINT_PATH, device)
    test_set = load_test_set()
    for i, (name_a, name_b) in enumerate(CLASS_PAIRS):
        image_a, index_a = pick_by_class(test_set, name_a)
        image_b, index_b = pick_by_class(test_set, name_b)
        print(f"picked {name_a}: index {index_a}")
        print(f"picked {name_b}: index {index_b}")
        images = torch.stack([image_a, image_b]).to(device)
        means = encode_means(model, images)
        print(f"mu shape: {tuple(means.shape)}")
        z = interpolate_latents(means[0], means[1], STEPS)
        print(f"z shape: {tuple(z.shape)}")
        print(f"first point equals mu_a: {torch.equal(z[0], means[0])}")
        print(f"last point equals mu_b: {torch.equal(z[-1], means[1])}")
        decoded = decode_images(model, z)
        print(f"images shape: {tuple(decoded.shape)}")
        path = save_interpolation_row(
            images.cpu(), decoded.cpu(), OUTPUT_DIR / f"interpolation_{i}.png"
        )
        print(f"saved {name_a} -> {name_b}: {path}")


if __name__ == "__main__":
    main()
