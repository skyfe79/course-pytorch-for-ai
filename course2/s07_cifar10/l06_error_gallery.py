import argparse
from collections import Counter

import matplotlib.pyplot as plt
import torch

from common.plotting import save_figure
from s07_cifar10.l05_per_class_accuracy import train_model


def collect_errors(
    model, loader, device,
) -> list[tuple[torch.Tensor, int, int]]:
    wrong = []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            predictions = model(images.to(device)).argmax(dim=1).cpu()
            for index in (predictions != labels).nonzero().flatten():
                wrong.append((
                    images[index].cpu().clone(),
                    labels[index].item(),
                    predictions[index].item(),
                ))
    return wrong


def denormalize(x, mean, std) -> torch.Tensor:
    mean = torch.as_tensor(mean, dtype=x.dtype, device=x.device)
    std = torch.as_tensor(std, dtype=x.dtype, device=x.device)
    return (x * std[:, None, None] + mean[:, None, None]).clamp(0, 1)


def plot_errors(wrong, class_names, mean, std):
    fig, axes = plt.subplots(4, 6, figsize=(12, 8), squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, (image, true_label, pred_label) in zip(axes.flat, wrong[:24]):
        restored = denormalize(image, mean, std)
        ax.imshow(restored.permute(1, 2, 0))
        ax.set_title(
            f"{class_names[true_label]} → {class_names[pred_label]}",
            fontsize=9,
        )
    if not wrong:
        fig.suptitle("No misclassified samples")
    fig.tight_layout()
    return save_figure(fig, "outputs/s07_cifar10/error_gallery.png")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    model, device, val_loader, class_names, mean, std = train_model(
        quick=args.quick,
    )
    wrong = collect_errors(model, val_loader, device)
    print(f"Errors: {len(wrong)} / {len(val_loader.dataset)}")
    pair_counts = Counter((true, pred) for _, true, pred in wrong)
    print("Most common true → predicted pairs:")
    for (true, pred), count in pair_counts.most_common(5):
        print(f"{class_names[true]} → {class_names[pred]}  {count}")
    if wrong:
        image = wrong[0][0]
        restored = denormalize(image, mean, std)
        print(
            f"Image range: normalized "
            f"[{image.min().item():.4f}, {image.max().item():.4f}] → "
            f"denormalized "
            f"[{restored.min().item():.4f}, {restored.max().item():.4f}]"
        )
    path = plot_errors(wrong, class_names, mean, std)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
