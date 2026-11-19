from pathlib import Path

import matplotlib.pyplot as plt
import torch

from s03_optimizers.l09_lr_schedule import warmup_cosine


STEPS_PER_EPOCH = 235
OUTPUT_PATH = Path("outputs/s03_optimizers/lr_schedule.png")


def trace_schedule(base_lr, warmup_steps, total_steps):
    p = torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([p], lr=base_lr)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: warmup_cosine(s, warmup_steps, total_steps)
    )
    learning_rates = []
    for _ in range(total_steps):
        learning_rates.append(sched.get_last_lr()[0])
        opt.step()
        sched.step()
    return learning_rates


def trace_epoch_schedule(base_lr, warmup_steps, total_steps, steps_per_epoch):
    return [
        base_lr * warmup_cosine(
            (step // steps_per_epoch) * steps_per_epoch,
            warmup_steps,
            total_steps,
        )
        for step in range(total_steps)
    ]


if __name__ == "__main__":
    base_lr = 1e-3
    epochs = 5
    total_steps = epochs * STEPS_PER_EPOCH
    warmup_steps = 100
    step_lrs = trace_schedule(base_lr, warmup_steps, total_steps)
    epoch_lrs = trace_epoch_schedule(
        base_lr, warmup_steps, total_steps, STEPS_PER_EPOCH
    )

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(step_lrs, label="Step-wise")
    ax.step(
        range(total_steps), epoch_lrs, where="post", label="Epoch-wise (held)"
    )
    ax.axvline(warmup_steps, color="gray", linestyle="--", label="Warmup end")
    ax.set_xlabel("optimizer step")
    ax.set_ylabel("learning rate")
    ax.set_title("Linear warmup + cosine annealing")
    ax.legend()
    fig.tight_layout()
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT_PATH, dpi=150)
    plt.close(fig)
    print(f"Saved: {OUTPUT_PATH}")

    for run_epochs, run_warmup in ((epochs, warmup_steps), (10, 200)):
        run_total = run_epochs * STEPS_PER_EPOCH
        rates = (
            step_lrs
            if run_epochs == epochs and run_warmup == warmup_steps
            else trace_schedule(base_lr, run_warmup, run_total)
        )
        peak = max(rates)
        peak_step = rates.index(peak)
        print(
            f"epochs={run_epochs}, total_steps={run_total}, "
            f"warmup_steps={run_warmup}: start={rates[0]:.6g}, "
            f"max={peak:.6g} (step={peak_step}), last={rates[-1]:.6g}"
        )
