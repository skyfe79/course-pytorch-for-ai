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


def unfreeze(
    model: nn.Module,
    prefixes: tuple[str, ...] = ("layer4",),
) -> int:
    count = 0
    for name, parameter in model.named_parameters():
        if name.startswith(prefixes):
            parameter.requires_grad_(True)
            count += parameter.numel()
    return count


def main() -> None:
    torch.manual_seed(0)
    model = build_model()
    trainable = sum(
        parameter.numel() for parameter in trainable_parameters(model)
    )
    print(f"baseline trainable params: {trainable}")
    unfrozen = unfreeze(model)
    trainable = sum(
        parameter.numel() for parameter in trainable_parameters(model)
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    print(f"layer4 unfrozen params: {unfrozen}")
    print(f"unfreeze_layer4 trainable params: {trainable}")
    print(f"total params: {total}")
    names = [
        name for name, parameter in model.named_parameters()
        if parameter.requires_grad
    ]
    assert all(name.startswith(("layer4.", "fc.")) for name in names)
    for name in names[:3] + names[-2:]:
        print(f"trainable parameter: {name}")

    images = torch.randn(4, 3, 224, 224)
    model.eval()
    with torch.inference_mode():
        logits = model(images)
    print(f"output shape: {logits.shape}")


if __name__ == "__main__":
    main()
