import torch
from torch import nn
from torchvision.models import ResNet18_Weights, resnet18

from common.seed import set_seed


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


def freeze_bn(model: nn.Module) -> None:
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.eval()


def build_optimizer(
    model: nn.Module, backbone_lr: float, head_lr: float
) -> torch.optim.Optimizer:
    backbone_params = [
        p for n, p in model.named_parameters() if not n.startswith("fc.")
    ]
    for p in backbone_params:
        p.requires_grad_(True)
    groups = [
        {"params": backbone_params, "lr": backbone_lr},
        {"params": list(model.fc.parameters()), "lr": head_lr},
    ]
    return torch.optim.AdamW(groups)


def main() -> None:
    model = build_model()
    print(model.fc)
    trainable, total = count_params(model)
    print(f"trainable params: {trainable} / total params: {total}")
    for name, param in model.named_parameters():
        if param.requires_grad:
            print(f"trainable parameter: {name}")

    set_seed(0)
    x = torch.randn(8, 3, 224, 224)
    before = model.bn1.running_mean.clone()
    tracked = model.bn1.num_batches_tracked.item()
    model.train()
    with torch.no_grad():
        model(x)
    print(
        f"frozen backbone, BN mean unchanged: "
        f"{torch.equal(before, model.bn1.running_mean)}"
    )
    before_values = ", ".join(f"{value:.4f}" for value in before[:3].tolist())
    after_values = ", ".join(
        f"{value:.4f}" for value in model.bn1.running_mean[:3].tolist()
    )
    print(f"running_mean before: [{before_values}]")
    print(f"running_mean after: [{after_values}]")
    print(
        f"num_batches_tracked: {tracked} → "
        f"{model.bn1.num_batches_tracked.item()}"
    )
    print(f"model.bn1.weight.requires_grad: {model.bn1.weight.requires_grad}")

    model.train()
    freeze_bn(model)
    before = model.bn1.running_mean.clone()
    tracked = model.bn1.num_batches_tracked.item()
    with torch.no_grad():
        model(x)
    print(
        f"frozen BN, mean unchanged: "
        f"{torch.equal(before, model.bn1.running_mean)}"
    )
    print(
        f"num_batches_tracked: {tracked} → "
        f"{model.bn1.num_batches_tracked.item()}"
    )
    print(
        f"model.training: {model.training}, "
        f"model.bn1.training: {model.bn1.training}"
    )

    optimizer = build_optimizer(model, backbone_lr=1e-4, head_lr=1e-3)
    for index, group in enumerate(optimizer.param_groups):
        params = sum(p.numel() for p in group["params"])
        print(f"group {index}: lr={group['lr']}, params={params}")
    trainable, total = count_params(model)
    print(f"trainable params: {trainable} / total params: {total}")
    print(f"model.bn1.training after optimizer: {model.bn1.training}")


if __name__ == "__main__":
    main()
