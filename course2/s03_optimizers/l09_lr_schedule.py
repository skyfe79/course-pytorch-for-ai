import math

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision.transforms import v2


def warmup_cosine(step, warmup_steps, total_steps):
    if step < warmup_steps:
        return (step + 1) / warmup_steps
    progress = (step - warmup_steps) / (total_steps - warmup_steps)
    return 0.5 * (1 + math.cos(math.pi * progress))


def make_warmup_cosine(optimizer, warmup_steps, total_steps):
    return torch.optim.lr_scheduler.LambdaLR(
        optimizer, lambda s: warmup_cosine(s, warmup_steps, total_steps)
    )


if __name__ == "__main__":
    transform = v2.Compose([v2.ToImage(), v2.ToDtype(torch.float32, scale=True)])
    train_set = datasets.FashionMNIST(
        root="data", train=True, download=False, transform=transform
    )
    train_loader = DataLoader(train_set, batch_size=256, shuffle=True)
    epochs = 5
    total_steps = epochs * len(train_loader)
    warmup_steps = 100
    print(
        f"len(train_loader)={len(train_loader)}, total_steps={total_steps}, "
        f"warmup_steps={warmup_steps}"
    )

    model = nn.Sequential(
        nn.Flatten(), nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)
    )
    base_lr = 1e-3
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=base_lr, weight_decay=0.01
    )
    scheduler = make_warmup_cosine(optimizer, warmup_steps, total_steps)
    sample_steps = {
        0,
        warmup_steps - 1,
        warmup_steps,
        warmup_steps + (total_steps - warmup_steps) // 2,
        total_steps - 1,
    }
    print(
        f"step=0: naive={0 / warmup_steps:.1f}, "
        f"step+1={warmup_cosine(0, warmup_steps, total_steps):.6g}"
    )
    for step in range(total_steps):
        multiplier = warmup_cosine(step, warmup_steps, total_steps)
        expected_lr = base_lr * multiplier
        actual_lr = scheduler.get_last_lr()[0]
        assert math.isclose(actual_lr, expected_lr, rel_tol=1e-12, abs_tol=1e-15)
        if step in sample_steps:
            print(
                f"step={step:4d}: multiplier={multiplier:.6g}, "
                f"lr={expected_lr:.6g}, scheduler_lr={actual_lr:.6g}"
            )
        optimizer.step()
        scheduler.step()
    print(f"PASS: LambdaLR agrees with warmup_cosine for {total_steps} steps")
