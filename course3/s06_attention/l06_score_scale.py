import math

import torch
import torch.nn.functional as F

from common.seed import set_seed


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)

    for d in [16, 64, 256]:
        q = torch.randn(10000, d)
        k = torch.randn(10000, d)
        score = (q * k).sum(dim=-1)
        print(f"d={d}  score var={score.var().item():.2f}")

    d, T = 256, 64
    q = torch.randn(T, d)
    k = torch.randn(T, d)
    score = q @ k.T
    scaled = score / math.sqrt(d)
    weights_raw = F.softmax(score, dim=-1)
    weights_scaled = F.softmax(scaled, dim=-1)

    print(f"score shape: {tuple(score.shape)}")
    print(f"score var: {score.var().item():.2f}")
    print(f"scaled var: {scaled.var().item():.3f}")
    print(
        f"raw    mean max weight: "
        f"{weights_raw.max(dim=-1).values.mean().item():.4f}"
    )
    print(
        f"scaled mean max weight: "
        f"{weights_scaled.max(dim=-1).values.mean().item():.4f}"
    )
    print(f"raw    top-3 weights: {torch.topk(weights_raw[0], 3).values}")
    print(f"scaled top-3 weights: {torch.topk(weights_scaled[0], 3).values}")


if __name__ == "__main__":
    main()
