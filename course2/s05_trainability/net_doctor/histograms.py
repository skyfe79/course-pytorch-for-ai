import matplotlib.pyplot as plt

from common.plotting import save_figure


def plot_layer_histograms(
    values_by_layer, title, out_path, layers_to_show=(1, 5, 10, 15, 20),
):
    fig, axes = plt.subplots(
        1, len(layers_to_show), figsize=(3 * len(layers_to_show), 3),
        squeeze=False,
    )
    for ax, i in zip(axes[0], layers_to_show):
        ax.hist(values_by_layer[f"layer{i}"].flatten().numpy(), bins=50)
        ax.set_title(f"layer {i}")
    fig.suptitle(title)
    fig.tight_layout()
    return save_figure(fig, out_path)
