import torch
import torch.nn as nn
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed


ACCUM_STEPS = 4
MICRO_BATCH = 8


def show_grad_sum():
    torch.manual_seed(0)
    layer = nn.Linear(3, 1)
    x, y = torch.randn(8, 3), torch.randn(8, 1)
    grads = []
    for mx, my in zip(x.split(2), y.split(2)):
        layer.zero_grad()
        F.mse_loss(layer(mx), my).backward()
        grads.append(layer.weight.grad.clone())
    layer.zero_grad()
    for k, (mx, my) in enumerate(zip(x.split(2), y.split(2)), 1):
        loss = F.mse_loss(layer(mx), my)
        loss.backward()
        values = ", ".join(f"{v:.4f}" for v in layer.weight.grad.flatten())
        print(f"after micro-batch {k}: weight.grad = [{values}]")
    accumulated = layer.weight.grad.clone()
    summed = torch.stack(grads).sum(dim=0)
    values = ", ".join(f"{v:.4f}" for v in summed.flatten())
    print(f"sum of separate grads: [{values}]")
    print(f"match: {torch.allclose(accumulated, summed)}")


def main():
    set_seed(0)
    device = get_device()
    show_grad_sum()


if __name__ == "__main__":
    main()
