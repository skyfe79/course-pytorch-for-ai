from collections.abc import Callable
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from common.plotting import save_figure
from s06_cnn.filter_lab.cnn import load_mnist, load_model


def plot_feature_maps(
    image: torch.Tensor,
    records: dict[str, torch.Tensor],
    out_path: Path,
) -> Path:
    fig, axes = plt.subplots(
        1 + len(records), 17, figsize=(24, 9), squeeze=False,
        gridspec_kw={"width_ratios": [2.8] + [1] * 16},
        layout="constrained",
    )
    for ax in axes.flat:
        ax.axis("off")

    axes[0, 0].text(
        0, 0.5, f"input\n{tuple(image.shape)}",
        transform=axes[0, 0].transAxes, va="center", fontsize=10,
    )
    axes[0, 1].imshow(image[0], cmap="gray", vmin=0, vmax=1)

    for row, (name, output) in enumerate(records.items(), start=1):
        axes[row, 0].text(
            0, 0.5, f"{name}\n{tuple(output.shape)}",
            transform=axes[row, 0].transAxes, va="center", fontsize=10,
        )
        maps = output[0, :16]
        vmin = maps.min().item()
        vmax = maps.max().item()
        for channel, feature_map in enumerate(maps):
            ax = axes[row, channel + 1]
            ax.imshow(feature_map, cmap="viridis", vmin=vmin, vmax=vmax)
            ax.set_title(f"ch {channel}", fontsize=9)

    return save_figure(fig, out_path)


def main() -> None:
    try:
        model = load_model()
    except FileNotFoundError as error:
        print(error)
        return

    image, label = load_mnist(train=False)[0]
    print(f"Label: {label}")
    print(f"Image shape: {tuple(image.shape)}")
    records: dict[str, torch.Tensor] = {}

    def make_hook(
        name: str,
    ) -> Callable[[nn.Module, tuple[torch.Tensor, ...], torch.Tensor], None]:
        def hook(
            module: nn.Module,
            args: tuple[torch.Tensor, ...],
            output: torch.Tensor,
        ) -> None:
            records[name] = output.detach().cpu()

        return hook

    layers = [
        ("conv1", model.conv1),
        ("pool1", model.pool1),
        ("conv2", model.conv2),
        ("pool2", model.pool2),
    ]
    handles = [m.register_forward_hook(make_hook(n)) for n, m in layers]
    try:
        with torch.no_grad():
            logits = model(image.unsqueeze(0))
    finally:
        for h in handles:
            h.remove()

    print(f"Predicted class: {logits.argmax(dim=1).item()}")
    for name, output in records.items():
        print(f"{name}  {tuple(output.shape)}")
    print(f"Hooks left on conv1: {len(model.conv1._forward_hooks)}")

    out_path = plot_feature_maps(
        image, records, Path("outputs/filter_lab/feature_maps.png")
    )
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
