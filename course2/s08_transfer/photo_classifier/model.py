import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18


def build_model(num_classes: int = 3) -> nn.Module:
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.requires_grad_(False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def freeze_bn(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def trainable_parameters(model: nn.Module) -> list[nn.Parameter]:
    return [
        parameter
        for parameter in model.parameters()
        if parameter.requires_grad
    ]


def main() -> None:
    torch.manual_seed(0)
    model = build_model()
    trainable = sum(
        parameter.numel() for parameter in trainable_parameters(model)
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"trainable params: {trainable} / total params: {total}")
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            print(f"trainable parameter: {name}")

    images = torch.randn(4, 3, 224, 224)
    model.eval()
    with torch.inference_mode():
        logits = model(images)
    print(f"output shape: {logits.shape}")


if __name__ == "__main__":
    main()
