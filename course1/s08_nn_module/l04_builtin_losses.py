import torch
import torch.nn.functional as F
from torch import nn

from common.seed import set_seed


def mse_by_hand(pred, y):
    return ((pred - y) ** 2).mean()


def bce_by_hand(logit, y01):
    return -(
        y01 * F.logsigmoid(logit) + (1 - y01) * F.logsigmoid(-logit)
    ).mean()


def cross_entropy_by_hand(logits, labels):
    log_probs = logits - torch.logsumexp(logits, dim=-1, keepdim=True)
    n = logits.shape[0]
    return -log_probs[torch.arange(n), labels].mean()


def compare_builtin_losses():
    dtype = torch.float64
    pred = torch.randn(6, dtype=dtype)
    y = torch.randn(6, dtype=dtype)
    logit = torch.randn(6, dtype=dtype)
    y01 = torch.randint(0, 2, (6,)).to(torch.float64)
    logits = torch.randn(6, 3, dtype=dtype)
    labels = torch.randint(0, 3, (6,))
    print(f"{labels.dtype=}")

    mse = nn.MSELoss()(pred, y)
    bce = nn.BCEWithLogitsLoss()(logit, y01)
    ce = nn.CrossEntropyLoss()(logits, labels)
    comparisons = [
        ("MSELoss", mse, mse_by_hand(pred, y)),
        ("BCEWithLogitsLoss", bce, bce_by_hand(logit, y01)),
        ("CrossEntropyLoss", ce, cross_entropy_by_hand(logits, labels)),
    ]
    for name, builtin, hand in comparisons:
        print(
            f"{name:<17} {builtin.item():.6f}  by hand {hand.item():.6f}  "
            f"allclose={torch.allclose(builtin, hand)}"
        )


def main():
    set_seed(0)
    compare_builtin_losses()


if __name__ == "__main__":
    main()
