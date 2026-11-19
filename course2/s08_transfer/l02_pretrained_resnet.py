from pathlib import Path

import torch
from torchvision.models import ResNet18_Weights, resnet18


def load_model() -> tuple[ResNet18_Weights, torch.nn.Module]:
    weights = ResNet18_Weights.DEFAULT
    cache_path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    print(f"weights cache: {cache_path}")
    print(f"cached before load: {cache_path.is_file()}")
    model = resnet18(weights=weights).eval()
    print(weights)
    print(f"DEFAULT == IMAGENET1K_V1: {weights == ResNet18_Weights.IMAGENET1K_V1}")
    print(f"categories: {len(weights.meta['categories'])}")
    print(model.fc)
    print(f"model.training: {model.training}")
    return weights, model


def main() -> None:
    load_model()


if __name__ == "__main__":
    main()
