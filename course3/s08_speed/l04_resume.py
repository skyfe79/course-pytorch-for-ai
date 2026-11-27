import dataclasses
import random
from pathlib import Path

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import make_config
from s07_gpt.mini_gpt.model import GPT
from s07_gpt.mini_gpt.train import MIN_LR_RATIO, make_lr_lambda


CKPT_PATH = Path("checkpoints/s08_speed/resume_demo.pt")
ACCUM_STEPS = 2
MICRO_BATCH = 8
TOTAL_STEPS = 12
STOP_STEP = 6
WARMUP_STEPS = 2
ATOL = 1e-5


def make_demo_config():
    return dataclasses.replace(make_config(), block_size=64, d_model=96,
                               n_heads=4, n_layers=2)


def sample_batch(data, block_size):
    starts = [random.randrange(len(data) - block_size - 1)
              for _ in range(MICRO_BATCH)]
    x = torch.stack([data[s:s + block_size] for s in starts])
    y = torch.stack([data[s + 1:s + block_size + 1] for s in starts])
    return x, y


def build(config, device):
    model = GPT(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, make_lr_lambda(WARMUP_STEPS, TOTAL_STEPS, MIN_LR_RATIO)
    )
    return model, optimizer, scheduler


def device_rng_state(device):
    if device.type == "mps":
        return torch.mps.get_rng_state()
    if device.type == "cuda":
        return torch.cuda.get_rng_state_all()
    return None


def set_device_rng_state(device, state):
    if device.type == "mps":
        torch.mps.set_rng_state(state)
    elif device.type == "cuda":
        torch.cuda.set_rng_state_all(state)


def save_checkpoint(path, model, optimizer, scheduler, step, position, device):
    state = {"model": model.state_dict(), "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(), "step": step,
             "position": position}
    state["python_rng"] = random.getstate()
    state["torch_rng"] = torch.get_rng_state()
    state["device_rng"] = device_rng_state(device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)


def show_checkpoint(path):
    state = torch.load(path, weights_only=True)
    print(f"saved {path} | {path.stat().st_size / 1e6:.2f} MB")
    print(f"keys: {list(state)}")
    print(f"step {state['step']} | position {state['position']}")
    keys = sorted(next(iter(state["optimizer"]["state"].values())))
    print(f"optimizer state tensors per parameter: {keys}")
    print(f"scheduler last_epoch {state['scheduler']['last_epoch']} | "
          f"base lr {state['scheduler']['base_lrs']}")


def train(model, optimizer, scheduler, data, config, device, step,
          position, stop, ckpt_path=None):
    optimizer.zero_grad(set_to_none=True)
    losses, step_loss = {}, 0.0
    while step < stop:
        x, y = sample_batch(data, config.block_size)
        x, y = x.to(device), y.to(device)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                               y.view(-1)) / ACCUM_STEPS
        loss.backward()
        step_loss += loss.item()
        position += 1
        if position % ACCUM_STEPS == 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            lr = optimizer.param_groups[0]["lr"]
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            print(f"step {step:>2} | position {position:>2} | "
                  f"lr {lr:.2e} | loss {step_loss:.4f}")
            losses[step] = step_loss
            step_loss = 0.0
            if ckpt_path is not None and step == STOP_STEP:
                save_checkpoint(ckpt_path, model, optimizer, scheduler,
                                step, position, device)
    return losses


def load_checkpoint(path, model, optimizer, scheduler, device,
                    restore_rng=True):
    state = torch.load(path, weights_only=True)
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    if restore_rng:
        rng = state["python_rng"]
        random.setstate((rng[0], tuple(rng[1]), rng[2]))
        torch.set_rng_state(state["torch_rng"])
        set_device_rng_state(device, state["device_rng"])
    return state["step"], state["position"]


def compare(reference, resumed, label):
    ok = True
    for s, b in resumed.items():
        a = reference[s]
        print(f"step {s:>2} | uninterrupted {a:.6f} | "
              f"resumed {b:.6f} | diff {abs(a - b):.2e}")
        try:
            torch.testing.assert_close(torch.tensor(b), torch.tensor(a),
                                       rtol=0, atol=ATOL)
        except AssertionError:
            ok = False
    print(f"{label}: same within atol {ATOL}: {ok}")


def resume_run(config, data, device, restore_rng):
    set_seed(123)
    model, optimizer, scheduler = build(config, device)
    step, position = load_checkpoint(CKPT_PATH, model, optimizer, scheduler,
                                     device, restore_rng)
    print(f"resumed at step {step} | position {position} | "
          f"lr {optimizer.param_groups[0]['lr']:.2e}")
    return train(model, optimizer, scheduler, data, config, device, step,
                 position, TOTAL_STEPS)


def main():
    device = get_device()
    _, train_data, _ = load_stream("en_char", "train")
    config = make_demo_config()
    set_seed(0)
    model, optimizer, scheduler = build(config, device)
    print(f"uninterrupted run to step {TOTAL_STEPS}")
    reference = train(model, optimizer, scheduler, train_data, config, device,
                      0, 0, TOTAL_STEPS, CKPT_PATH)
    show_checkpoint(CKPT_PATH)
    print("resume without restoring RNG state")
    resumed = resume_run(config, train_data, device, restore_rng=False)
    compare(reference, resumed, "without RNG")
    print("resume with RNG state")
    resumed = resume_run(config, train_data, device, restore_rng=True)
    compare(reference, resumed, "with RNG")


if __name__ == "__main__":
    main()
