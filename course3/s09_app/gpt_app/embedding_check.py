from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
import torch
import torch.nn.functional as F

from common.linalg_tools import pca_fit, pca_project
from common.plotting import save_figure
from common.seed import set_seed
from s09_app.gpt_app.compare_tokenizers import load_best
from s09_app.gpt_app.ko_data import build_stream, load_reviews


KOREAN_FONTS = ["AppleGothic", "Malgun Gothic", "NanumGothic"]
INSTALLED_FONTS = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [
    name for name in KOREAN_FONTS if name in INSTALLED_FONTS
] or ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

OUT_PATH = Path("outputs/s09_app/gpt_app/embedding_pca.png")
SYLLABLE_QUERIES = ["재", "잼", "좋", "싫", "별", "최"]
JAMO_QUERIES = [
    ("ᄀ", "initial ㄱ"),
    ("ᅡ", "vowel ㅏ"),
    ("ᆨ", "final ㄱ"),
]


def embedding(model):
    W = model.tok_emb.weight
    print(
        f"Embedding shape: {tuple(W.shape)}"
        f" | tied: {W is model.lm_head.weight}"
    )
    return W.detach().cpu().float()


def neighbours(W, tok, token, k=5):
    query_id = tok.stoi[token]
    similarities = F.cosine_similarity(W, W[query_id].unsqueeze(0), dim=1)
    similarities[:4] = -float("inf")
    similarities[query_id] = -float("inf")
    values, ids = similarities.topk(min(k, len(tok) - 5))
    return [
        (tok.vocab[i], value)
        for i, value in zip(ids.tolist(), values.tolist())
    ]


def print_neighbours(W, tok, counts, token, label=None):
    query = repr(token) if label is None else (
        f"{label} (U+{ord(token):04X})"
    )
    entries = []
    for neighbour, cosine in neighbours(W, tok, token):
        display = repr(neighbour)
        if label is not None:
            display += f" U+{ord(neighbour):04X}"
        count = counts[tok.stoi[neighbour]].item()
        entries.append(f"{display}(cos {cosine:.2f}, count {count})")
    count = counts[tok.stoi[token]].item()
    print(f"{query} | count {count}: {', '.join(entries)}")


def plot_pca(W, tok, counts):
    candidates = [
        i for i, token in enumerate(tok.vocab)
        if i >= 4 and token != " " and "가" <= token <= "힣"
    ]
    ranked = sorted(candidates, key=lambda i: counts[i].item(), reverse=True)
    top = ranked[:200]
    X = W[top].to(torch.float64)
    mean, components, explained = pca_fit(X, 2)
    Z = pca_project(X, mean, components)
    ratio = (explained / explained.sum())[:2]
    print(
        f"Syllable PCA: {len(top)} tokens | PC1+PC2 explain"
        f" {ratio.sum():.1%} of the variance"
        f" (PC1 {ratio[0]:.1%}, PC2 {ratio[1]:.1%})"
    )
    fig, ax = plt.subplots(figsize=(12, 10))
    ax.scatter(Z[:, 0], Z[:, 1], s=16, alpha=0.6)
    for i, (x, y) in zip(top, Z.tolist()):
        ax.annotate(
            tok.vocab[i], (x, y), fontsize=7, xytext=(2, 2),
            textcoords="offset points",
        )
    ax.set_title(f"Top {len(top)} syllable embeddings by train count")
    ax.set_xlabel(f"PC 1 ({ratio[0]:.1%})")
    ax.set_ylabel(f"PC 2 ({ratio[1]:.1%})")
    ax.grid(True, alpha=0.2)
    fig.tight_layout()
    save_figure(fig, OUT_PATH)
    print(f"Saved: {OUT_PATH}")


def main():
    set_seed(0)
    loaded = {}
    for name in ("ko_syllable", "ko_jamo"):
        result = load_best(name)
        if result is None:
            tokenizer = name.removeprefix("ko_")
            print(
                "Missing checkpoint. Run: uv run python -m "
                f"s09_app.gpt_app.train_ko --tokenizer {tokenizer}"
            )
            return
        loaded[name] = result
    reviews = load_reviews("train")
    learned = {}
    for name, (model, tok, _) in loaded.items():
        print(f"\n{name}")
        W = embedding(model)
        stream = torch.tensor(build_stream(reviews, tok), dtype=torch.long)
        counts = torch.bincount(stream, minlength=len(tok))
        learned[name] = W, tok, counts
        if name == "ko_syllable":
            for token in SYLLABLE_QUERIES:
                print_neighbours(W, tok, counts, token)
        else:
            for token, label in JAMO_QUERIES:
                print_neighbours(W, tok, counts, token, label)
            initial = W[tok.stoi["ᄀ"]]
            final = W[tok.stoi["ᆨ"]]
            cosine = F.cosine_similarity(initial, final, dim=0).item()
            print(f"Initial/final cosine: {cosine:.4f}")
    print()
    plot_pca(*learned["ko_syllable"])


if __name__ == "__main__":
    main()
