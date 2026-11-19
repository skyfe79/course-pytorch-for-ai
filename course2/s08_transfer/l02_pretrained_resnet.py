import argparse
from pathlib import Path

import torch
from PIL import Image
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


def predict(
    weights: ResNet18_Weights,
    model: torch.nn.Module,
    path: str | Path,
    k: int = 5,
) -> None:
    preprocess = weights.transforms()
    print(preprocess)
    with Image.open(path) as image:
        img = image.convert("RGB")
    print(f"original image size: {img.size}")
    x = preprocess(img)
    print(f"image tensor shape: {tuple(x.shape)}")
    x = x.unsqueeze(0)
    print(f"batch tensor shape: {tuple(x.shape)}")
    print(f"normalized min/max: {x.min().item():.3f} / {x.max().item():.3f}")

    with torch.inference_mode():
        logits = model(x)
        probs = logits.softmax(dim=1)
        top_probs, top_indices = probs.topk(k, dim=1)
    print("rank | probability | category")
    for rank, (prob, index) in enumerate(
        zip(top_probs[0].tolist(), top_indices[0].tolist()), start=1
    ):
        category = weights.meta["categories"][index]
        print(f"{rank:4d} | {prob:10.2%} | {category}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--photo", type=Path, default=Path("assets/filter_lab/gyeongbokgung_pond.jpg")
    )
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.top <= 1000:
        parser.error("--top must be between 1 and 1000")
    if not args.photo.is_file():
        print(f"Photo file not found: {args.photo}")
        return

    weights, model = load_model()
    predict(weights, model, args.photo, k=args.top)


if __name__ == "__main__":
    main()
