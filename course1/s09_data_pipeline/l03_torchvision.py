import torch
from torchvision import datasets
from torchvision.transforms import v2


DATA_ROOT = "data"


def load_raw(root):
    mnist = datasets.MNIST(root=root, train=True, download=True)
    fashion_mnist = datasets.FashionMNIST(
        root=root, train=True, download=True
    )
    return mnist, fashion_mnist


def describe_raw(name, dataset):
    print(f"{name}: len(dataset)={len(dataset)} samples")
    img, label = dataset[0]
    print(f"type(img)={type(img)}, size={img.size}, mode={img.mode}")
    print(f"label={label}, class={dataset.classes[label]}")
    print(f"classes={dataset.classes}")
    print(f"raw pixel range={img.getextrema()}")


def describe(stage, x):
    if x.is_floating_point():
        minimum = f"{x.min().item():.4f}"
        maximum = f"{x.max().item():.4f}"
    else:
        minimum = f"{x.min().item()}"
        maximum = f"{x.max().item()}"
    print(
        f"{stage:<22} {type(x).__name__:<10} "
        f"dtype={str(x.dtype):<13} shape={str(tuple(x.shape)):<12} "
        f"min={minimum:>6} max={maximum:>6}"
    )


def step_by_step(img):
    x = v2.ToImage()(img)
    describe("ToImage", x)
    x = v2.ToDtype(torch.float32, scale=True)(x)
    describe("ToDtype(scale=True)", x)
    x = v2.Resize(32)(x)
    describe("Resize(32)", x)
    x = v2.Pad(2)(x)
    describe("Pad(2)", x)
    rgb = x.repeat(3, 1, 1)
    describe("RGB via repeat", rgb)
    gray = v2.Grayscale()(rgb)
    describe("Grayscale", gray)


def build_transform():
    return v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize(32),
            v2.Pad(2),
            v2.Grayscale(),
        ]
    )


def load_transformed(root, transform):
    ds = datasets.MNIST(root=root, train=True, transform=transform)
    x, y = ds[0]
    describe("Compose sample", x)
    print(f"label={y}")


def demo_transform_order(img):
    float_first = v2.Compose(
        [
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Resize(32),
        ]
    )
    resize_first = v2.Compose(
        [
            v2.ToImage(),
            v2.Resize(32),
            v2.ToDtype(torch.float32, scale=True),
        ]
    )
    difference = (float_first(img) - resize_first(img)).abs().max().item()
    print("Compose order: ToDtype -> Resize vs Resize -> ToDtype")
    print(f"max abs difference={difference:.8f}")


def main():
    mnist, fashion_mnist = load_raw(DATA_ROOT)
    describe_raw("MNIST", mnist)
    print()
    describe_raw("FashionMNIST", fashion_mnist)
    print()
    img, _ = mnist[0]
    step_by_step(img)
    print()
    transform = build_transform()
    load_transformed(DATA_ROOT, transform)
    print()
    demo_transform_order(img)


if __name__ == "__main__":
    main()
