import torch
import torch.nn as nn

from common.seed import set_seed


def rope(x, pos, theta):
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    angle = pos * theta
    cos = angle.cos()
    sin = angle.sin()
    return torch.stack(
        (x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1
    ).flatten(-2)


def score(q, k, p, s, theta):
    return torch.dot(rope(q, p, theta), rope(k, s, theta))


def table_score(q, k, p, s, pos_emb):
    return torch.dot(q + pos_emb.weight[p], k + pos_emb.weight[s])


@torch.no_grad()
def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, sci_mode=False)
    d = 8
    block_size = 16
    theta = 10000 ** (-torch.arange(0, d, 2) / d)
    q = torch.randn(d)
    k = torch.randn(d)
    print(f"theta: {theta}")
    print(f"q: {q}")
    print(f"k: {k}")
    score_a = score(q, k, 2, 5, theta)
    score_b = score(q, k, 12, 15, theta)
    print(f"rope score (2, 5): {score_a:.6f}")
    print(f"rope score (12, 15): {score_b:.6f}")
    torch.testing.assert_close(score_a, score_b)
    print("assert_close passed")
    print(f"rope score (2, 6): {score(q, k, 2, 6, theta):.6f}")

    pos_emb = nn.Embedding(block_size, d)
    table_a = table_score(q, k, 2, 5, pos_emb)
    table_b = table_score(q, k, 12, 15, pos_emb)
    print(f"table score (2, 5): {table_a:.6f}")
    print(f"table score (12, 15): {table_b:.6f}")
    print(f"table abs diff: {(table_a - table_b).abs():.6f}")
    print(f"allclose: {torch.allclose(table_a, table_b)}")


if __name__ == "__main__":
    main()
