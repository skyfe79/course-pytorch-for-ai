import torch
from torch import nn


def build_model():
    return nn.Sequential(
        nn.Flatten(),
        nn.Linear(784, 128),
        nn.ReLU(),
        nn.Linear(128, 64),
        nn.ReLU(),
        nn.Linear(64, 10),
    )


def load_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    model = build_model()
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def main():
    model = build_model()
    print(model)
    parameter_count = sum(
        parameter.numel() for parameter in model.parameters()
    )
    print(f"total parameters: {parameter_count}")

    images = torch.randn(64, 1, 28, 28)
    with torch.no_grad():
        logits = model(images)
    print(f"input shape: {tuple(images.shape)}")
    print(f"output shape: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
