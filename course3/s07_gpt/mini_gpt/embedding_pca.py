from pathlib import Path

import matplotlib.pyplot as plt
import torch

from common.linalg_tools import pca_fit, pca_project
from common.plotting import save_figure
from common.seed import set_seed
from s07_gpt.mini_gpt.config import ModelConfig, load_tokenizer
from s07_gpt.mini_gpt.model import GPT


BEST_PATH = Path("checkpoints/s07_gpt/mini_gpt/gpt_best.pt")
OUT_PATH = Path("outputs/s07_gpt/mini_gpt/embedding_pca.png")
GROUPS = {
    "vowel": lambda token: token in {"a", "e", "i", "o", "u"},
    "upper": lambda token: len(token) == 1 and token.isupper(),
    "lower": lambda token: len(token) == 1 and token.islower(),
    "punct": lambda token: len(token) == 1,
    "special": lambda token: token in {"<PAD>", "<UNK>", "<BOS>", "<EOS>"},
}


def group_of(token):
    return next(group for group, test in GROUPS.items() if test(token))


def label_of(token):
    return {" ": "␣", "\n": "\\n"}.get(token, token)


def project(weights):
    W = weights.detach().cpu().to(torch.float64)
    mean, components, explained = pca_fit(W, 2)
    return pca_project(W, mean, components), (explained / explained.sum())[:2]


def spread(Z, tokens):
    def mean_distance(points):
        distances = torch.cdist(points, points)
        return distances[~torch.eye(len(points), dtype=torch.bool)].mean()

    groups = [group_of(token) for token in tokens]
    baseline = mean_distance(Z[[g != "special" for g in groups]])
    ratios = {}
    for group in GROUPS:
        members = [g == group for g in groups]
        if group != "special" and sum(members) >= 2:
            ratios[group] = (mean_distance(Z[members]) / baseline).item()
    return ratios


def main():
    tok = load_tokenizer()
    tokens = tok.vocab
    ckpt = torch.load(BEST_PATH, map_location="cpu")
    config = ModelConfig(**ckpt["config"])
    trained = GPT(config)
    trained.load_state_dict(ckpt["model"])
    trained.eval()
    print(f"checkpoint: {BEST_PATH} (step {ckpt['step']})")
    set_seed(0)
    untrained = GPT(config)
    print(f"embedding: {tuple(trained.tok_emb.weight.shape)}")
    print(
        f"tied with lm_head: "
        f"{trained.lm_head.weight is trained.tok_emb.weight}"
    )

    fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
    groups = [group_of(token) for token in tokens]
    for ax, (name, model) in zip(
        axes, (("untrained", untrained), ("trained", trained))
    ):
        Z, ratio = project(model.tok_emb.weight)
        print(
            f"{name}: PC1+PC2 explain {ratio.sum():.1%} of the variance "
            f"(PC1 {ratio[0]:.1%}, PC2 {ratio[1]:.1%})"
        )
        for group, value in spread(Z, tokens).items():
            count = groups.count(group)
            print(f"  {group:<6} n={count:<3} spread {value:.2f}")
        for i, group in enumerate(GROUPS):
            points = Z[[g == group for g in groups]]
            ax.scatter(points[:, 0], points[:, 1], s=18, c=f"C{i}",
                       label=group)
        for token, (x, y) in zip(tokens, Z.tolist()):
            ax.annotate(label_of(token), (x, y), fontsize=8, xytext=(2, 2),
                        textcoords="offset points")
        title = "untrained (seed 0)" if name == "untrained" else (
            f"trained (step {ckpt['step']})"
        )
        ax.set_title(title)
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
    axes[1].legend()
    fig.tight_layout()
    save_figure(fig, OUT_PATH)
    print(f"Saved: {OUT_PATH}")


if __name__ == "__main__":
    main()
