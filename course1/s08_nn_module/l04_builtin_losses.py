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


def show_double_transform():
    logits = torch.randn(4, 3).requires_grad_()
    labels = torch.randint(0, 3, (4,))
    logit = torch.randn(4).requires_grad_()
    y01 = torch.randint(0, 2, (4,)).float()
    ce_loss = nn.CrossEntropyLoss()
    bce_loss = nn.BCEWithLogitsLoss()

    ce = ce_loss(logits, labels)
    ce.backward()
    ce_grad = logits.grad.abs().mean().item()
    logits.grad = None
    ce_wrong = ce_loss(torch.softmax(logits, dim=1), labels)
    ce_wrong.backward()
    ce_wrong_grad = logits.grad.abs().mean().item()
    print(
        f"CE loss: logits={ce.item():.6f}  "
        f"softmax-first={ce_wrong.item():.6f}"
    )
    print(
        f"CE mean|grad|: logits={ce_grad:.6f}  "
        f"softmax-first={ce_wrong_grad:.6f}"
    )

    bce = bce_loss(logit, y01)
    bce.backward()
    bce_grad = logit.grad.abs().mean().item()
    logit.grad = None
    bce_wrong = bce_loss(torch.sigmoid(logit), y01)
    bce_wrong.backward()
    bce_wrong_grad = logit.grad.abs().mean().item()
    print(
        f"BCE loss: logits={bce.item():.6f}  "
        f"sigmoid-first={bce_wrong.item():.6f}"
    )
    print(
        f"BCE mean|grad|: logits={bce_grad:.6f}  "
        f"sigmoid-first={bce_wrong_grad:.6f}"
    )


def train_few_steps(use_softmax):
    set_seed(0)
    centers = torch.tensor([[2.0, 0.0], [-1.0, 1.7], [-1.0, -1.7]])
    x = torch.cat([center + torch.randn(30, 2) * 0.5 for center in centers])
    labels = torch.arange(3).repeat_interleave(30)
    model = nn.Linear(2, 3)
    ce_loss = nn.CrossEntropyLoss()
    lr = 0.5
    steps = 50
    history = {}

    for step in range(steps + 1):
        out = model(x)
        if step % 10 == 0 or step == steps:
            with torch.no_grad():
                history[step] = ce_loss(out, labels).item()
        if step == steps:
            with torch.no_grad():
                accuracy = (out.argmax(dim=1) == labels).float().mean().item()
            break
        loss = ce_loss(
            torch.softmax(out, dim=1) if use_softmax else out, labels
        )
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= lr * p.grad
                p.grad.zero_()

    return history, accuracy


def compare_training():
    logits_history, logits_accuracy = train_few_steps(use_softmax=False)
    softmax_history, softmax_accuracy = train_few_steps(use_softmax=True)
    print("Training: cross-entropy measured on logits")
    print(f"{'step':>4}  {'logits':>8}  {'softmax-first':>13}")
    for step, loss in logits_history.items():
        print(f"{step:4d}  {loss:8.6f}  {softmax_history[step]:13.6f}")
    print(
        f"accuracy: logits={logits_accuracy:.2%}  "
        f"softmax-first={softmax_accuracy:.2%}"
    )


def main():
    set_seed(0)
    compare_builtin_losses()
    print()
    show_double_transform()
    print()
    compare_training()


if __name__ == "__main__":
    main()
