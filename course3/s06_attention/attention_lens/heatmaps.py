from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.plotting import save_figure
from s06_attention.attention_lens.task import describe, make_holdout
from s06_attention.attention_lens.train import load_model


N_EXAMPLES = 4
FIGURE_PATH = Path("outputs/s06_attention/attention_lens/heatmaps.png")


def get_weights(model, x):
    with torch.no_grad():
        logits, weights = model(x, return_weights=True)
    return logits, weights


def plot_heads(weights, tokens, path):
    n_examples, n_heads, seq_len, _ = weights.shape
    fig, axes = plt.subplots(
        n_examples,
        n_heads,
        figsize=(14, 3 * n_examples),
        squeeze=False,
        constrained_layout=True,
    )
    for i in range(n_examples):
        for h in range(n_heads):
            ax = axes[i, h]
            image = ax.imshow(weights[i, h], vmin=0, vmax=1, cmap="viridis")
            ax.set_xticks(range(seq_len))
            ax.set_yticks(range(seq_len))
            ax.set_xlabel("Key position")
            if h == 0:
                ax.set_ylabel(
                    f"Query position\nexample {i}: {describe(tokens[i])}",
                    fontsize=7,
                )
            else:
                ax.set_ylabel("Query position")
            if i == 0:
                ax.set_title(f"head {h}")
    fig.colorbar(
        image,
        ax=axes.ravel().tolist(),
        label="Attention weight",
        shrink=0.8,
    )
    return save_figure(fig, path)


def main():
    model = load_model()
    x, y, answer_pos = make_holdout()
    x = x[:N_EXAMPLES]
    y = y[:N_EXAMPLES]
    answer_pos = answer_pos[:N_EXAMPLES]
    _, weights = get_weights(model, x)
    for tokens, value, pos in zip(x, y, answer_pos):
        print(
            f"{describe(tokens)}  answer: {value.item()}, "
            f"answer position: {pos.item()}"
        )
    print(f"weights shape: {tuple(weights.shape)}")
    row_sums = weights.sum(dim=-1)
    rows_equal_one = torch.allclose(row_sums, torch.ones_like(row_sums))
    print(f"all rows sum to 1: {rows_equal_one}")
    path = plot_heads(weights, x, FIGURE_PATH)
    print(f"Saved figure: {path}")


if __name__ == "__main__":
    main()
