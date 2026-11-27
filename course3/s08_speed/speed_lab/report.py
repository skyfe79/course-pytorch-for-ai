from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager

from common.plotting import save_figure
from s08_speed.speed_lab import bench_generate, bench_train


KOREAN_FONTS = ["AppleGothic", "Malgun Gothic", "NanumGothic"]
INSTALLED_FONTS = {font.name for font in font_manager.fontManager.ttflist}
plt.rcParams["font.family"] = [
    name for name in KOREAN_FONTS if name in INSTALLED_FONTS
] or ["sans-serif"]
plt.rcParams["axes.unicode_minus"] = False

OUTPUT_PATH = Path("outputs/s08_speed/speed_lab/generate_latency.png")


def plot_latency(lengths, cached, uncached, path):
    fig, ax = plt.subplots(figsize=(9, 5), layout="constrained")
    ax.plot(lengths, cached, marker="o", label="KV 캐시 사용")
    ax.plot(lengths, uncached, marker="o", label="KV 캐시 미사용")
    ax.set_xlabel("출력 토큰 수")
    ax.set_ylabel("지연 시간 (ms)")
    ax.set_title("출력 길이에 따른 생성 지연 시간")
    ax.legend()
    ax.grid(True, alpha=0.25)
    return save_figure(fig, path)


def print_training_table(rows):
    print(
        f"{'setting':<22} | {'tokens/s':>12} | {'memory MB':>12}"
    )
    for row in rows:
        memory = row["memory_mb"]
        memory_text = "n/a" if memory is None else f"{memory:.2f}"
        print(
            f"{row['setting']:<22} | {row['tokens_per_sec']:>12.2f} | "
            f"{memory_text:>12}"
        )


def main():
    train_rows = bench_train.main()
    gen_rows = bench_generate.main()
    print("\ntraining throughput")
    print_training_table(train_rows)
    lengths = [row["new_tokens"] for row in gen_rows]
    cached = [row["cached_ms"] for row in gen_rows]
    uncached = [row["uncached_ms"] for row in gen_rows]
    saved_path = plot_latency(lengths, cached, uncached, OUTPUT_PATH)
    print(f"saved: {saved_path}")


if __name__ == "__main__":
    main()
