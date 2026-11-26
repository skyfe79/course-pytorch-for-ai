from pathlib import Path

import matplotlib.pyplot as plt
import torch
from matplotlib.patches import Rectangle

from common.plotting import save_figure
from s06_attention.attention_lens.task import describe, make_holdout
from s06_attention.attention_lens.train import load_model


N_EXAMPLES = 4
FIGURE_PATH = Path("outputs/s06_attention/attention_lens/heatmaps.png")


def get_weights(model, x):
    with torch.no_grad():
        logits, weights = model(x, return_weights=True)
    return logits, weights


def plot_heads(weights, tokens, answer_pos, path):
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
            ax.add_patch(
                Rectangle(
                    (answer_pos[i].item() - 0.5, seq_len - 1.5),
                    1,
                    1,
                    fill=False,
                    edgecolor="red",
                    linewidth=2,
                )
            )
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


def answer_weight_by_head(weights, answer_pos):
    last_weights = weights[:, :, -1, :]
    indices = answer_pos[:, None, None].expand(-1, weights.size(1), 1)
    answer_weights = last_weights.gather(-1, indices).squeeze(-1)
    matches = last_weights.argmax(dim=-1) == answer_pos.unsqueeze(1)
    return answer_weights.mean(dim=0), matches.float().mean(dim=0)


def main():
    model = load_model()
    x, y, answer_pos = make_holdout()
    example_x = x[:N_EXAMPLES]
    _, weights = get_weights(model, example_x)
    for tokens, value, pos in zip(
        example_x, y[:N_EXAMPLES], answer_pos[:N_EXAMPLES]
    ):
        print(
            f"{describe(tokens)}  answer: {value.item()}, "
            f"answer position: {pos.item()}"
        )
    print(f"weights shape: {tuple(weights.shape)}")
    row_sums = weights.sum(dim=-1)
    rows_equal_one = torch.allclose(row_sums, torch.ones_like(row_sums))
    print(f"all rows sum to 1: {rows_equal_one}")
    path = plot_heads(
        weights, example_x, answer_pos[:N_EXAMPLES], FIGURE_PATH
    )
    print(f"Saved figure: {path}")
    logits, holdout_weights = get_weights(model, x)
    accuracy = (logits[:, -1].argmax(dim=-1) == y).float().mean().item()
    mean_weights, answer_matches = answer_weight_by_head(
        holdout_weights, answer_pos
    )
    print(f"holdout examples: {x.size(0)}")
    print(f"holdout last-position accuracy: {accuracy:.4f}")
    print(f"uniform weight (1/{x.size(1)}): {1 / x.size(1):.4f}")
    print(
        f"{'head':>4}  {'mean weight on answer':>21}  "
        f"{'argmax == answer':>16}"
    )
    for h, (mean, match) in enumerate(zip(mean_weights, answer_matches)):
        print(f"{h:4d}  {mean.item():21.4f}  {match.item():16.4f}")


if __name__ == "__main__":
    main()
