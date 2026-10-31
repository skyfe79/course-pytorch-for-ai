from torchvision import datasets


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


def main():
    mnist, fashion_mnist = load_raw(DATA_ROOT)
    describe_raw("MNIST", mnist)
    print()
    describe_raw("FashionMNIST", fashion_mnist)


if __name__ == "__main__":
    main()
