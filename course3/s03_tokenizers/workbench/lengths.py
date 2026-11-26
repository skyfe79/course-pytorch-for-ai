from pathlib import Path
from statistics import mean, median, quantiles

import matplotlib.pyplot as plt
from matplotlib import font_manager

from common.plotting import save_figure
from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.roundtrip_check import load_validation_texts


KOREAN_FONTS = ["AppleGothic", "Malgun Gothic", "NanumGothic"]
INSTALLED_FONTS = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [
    name for name in KOREAN_FONTS if name in INSTALLED_FONTS
] or ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_PATH = Path("outputs/s03_tokenizers/workbench/lengths.png")


def collect_lengths(tokenizers, reviews):
    return {
        name: [len(tokenizers[name].encode(review)) for review in reviews]
        for name in ("ko_syllable", "ko_jamo")
    }


def main():
    tokenizers = load_tokenizers()
    _, reviews = load_validation_texts()
    lengths_by_name = collect_lengths(tokenizers, reviews)
    max_length = max(max(lengths) for lengths in lengths_by_name.values())
    bin_width = max(1, (max_length + 59) // 60)
    bins = list(range(0, max_length + bin_width + 1, bin_width))
    fig, axes = plt.subplots(
        2, 1, figsize=(9, 7), sharex=True, sharey=True,
        layout="constrained",
    )
    for ax, (name, lengths) in zip(axes, lengths_by_name.items()):
        p95 = quantiles(lengths, n=100, method="inclusive")[94]
        print(
            f"{name}: reviews={len(lengths)}, mean={mean(lengths):.2f}, "
            f"median={median(lengths):g}, p95={p95:.2f}, "
            f"max={max(lengths)}"
        )
        color = "tab:blue" if name == "ko_syllable" else "tab:orange"
        ax.hist(lengths, bins=bins, color=color, alpha=0.75)
        ax.set_title(name)
        ax.set_ylabel("리뷰 수")
        ax.grid(axis="y", alpha=0.25)
    axes[-1].set_xlabel("리뷰 하나의 토큰 수")
    axes[-1].set_xlim(left=0)
    fig.suptitle("같은 NSMC 검증 리뷰의 토큰 길이")
    saved_path = save_figure(fig, OUTPUT_PATH)
    print(f"Saved: {saved_path}")


if __name__ == "__main__":
    main()
