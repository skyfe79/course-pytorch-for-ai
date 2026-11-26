from collections import Counter
from itertools import accumulate
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

from common.plotting import save_figure
from s03_tokenizers.workbench.build import (
    load_nsmc_train_text,
    load_shakespeare_train_text,
    load_tokenizers,
)
from s03_tokenizers.workbench.roundtrip_check import load_validation_texts


KOREAN_FONTS = ["AppleGothic", "Malgun Gothic", "NanumGothic"]
INSTALLED_FONTS = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [
    name for name in KOREAN_FONTS if name in INSTALLED_FONTS
] or ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_PATH = Path("outputs/s03_tokenizers/workbench/coverage.png")


def coverage_curve(tok, train_text, validation_text):
    ranked = Counter(tok.units(train_text)).most_common()
    validation_counts = Counter(tok.units(validation_text))
    total = sum(validation_counts.values())
    assert ranked and total > 0
    counts_by_rank = [validation_counts[unit] for unit, _ in ranked]
    return [count / total for count in accumulate(counts_by_rank)]


def main():
    tokenizers = load_tokenizers()
    english_train = load_shakespeare_train_text()
    korean_train = load_nsmc_train_text()
    english_val, reviews = load_validation_texts()
    korean_val = "".join(reviews)
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    for name, tok in tokenizers.items():
        train = english_train if name == "en_char" else korean_train
        validation = english_val if name == "en_char" else korean_val
        curve = coverage_curve(tok, train, validation)
        ax.plot(range(1, len(curve) + 1), curve, label=name)
        checkpoints = ", ".join(
            f"k={k}: {curve[k - 1]:.4%}"
            for k in (10, 50, 100, 1000)
            if k <= len(curve)
        )
        print(
            f"{name}: ranked units={len(curve)}, {checkpoints}, "
            f"final coverage={curve[-1]:.4%}"
        )
    ax.set_xscale("log")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("어휘 크기 (학습 빈도 순위)")
    ax.set_ylabel("검증 텍스트 커버리지")
    ax.set_title("토큰 단위별 어휘 커버리지")
    ax.grid(True, alpha=0.25)
    ax.legend()
    saved_path = save_figure(fig, OUTPUT_PATH)
    print(f"Saved: {saved_path}")


if __name__ == "__main__":
    main()
