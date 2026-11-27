import torch
import torch.nn as nn
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import make_config
from s07_gpt.mini_gpt.model import GPT
from s07_gpt.mini_gpt.train import MIN_LR_RATIO, make_lr_lambda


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


def train_accum(model, train, config, device, accum_steps, micro_batch,
                opt_steps, generator):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(2, opt_steps, MIN_LR_RATIO)
    )
    optimizer.zero_grad(set_to_none=True)
    losses, step_loss = [], 0.0
    for i in range(opt_steps * accum_steps):
        x, y = get_batch(train, micro_batch, config.block_size, generator)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1)
        ) / accum_steps
        loss.backward()
        step_loss += loss.item()
        if (i + 1) % accum_steps == 0:
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            print(
                f"opt step {(i + 1) // accum_steps} | micro-batches {i + 1}"
                f" | lr {lr:.2e} | loss {step_loss:.4f} | grad norm {norm:.3f}"
            )
            losses.append(step_loss)
            step_loss = 0.0
    return losses


def main():
    set_seed(0)
    device = get_device()
    show_grad_sum()
    _, train, _ = load_stream("en_char", "train")
    config = make_config()
    print(
        f"micro batch {MICRO_BATCH} x {ACCUM_STEPS} steps"
        f" = effective batch {MICRO_BATCH * ACCUM_STEPS}"
    )
    set_seed(0)
    model = GPT(config).to(device)
    train_accum(
        model, train, config, device, ACCUM_STEPS, MICRO_BATCH, 6,
        torch.Generator().manual_seed(0),
    )


if __name__ == "__main__":
    main()
