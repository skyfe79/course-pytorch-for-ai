from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes: int = 3) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main() -> None:
    model = build_model()
    print(model.fc)
    trainable, total = count_params(model)
    print(f"trainable params: {trainable} / total params: {total}")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"trainable parameter: {name}")


if __name__ == "__main__":
    main()
