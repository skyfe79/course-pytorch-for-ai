import math

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import make_config
from s07_gpt.mini_gpt.model import GPT


def pick_amp_dtype(device_type):
    if device_type == "cuda":
        if torch.cuda.is_bf16_supported():
            return torch.bfloat16
        return torch.float16
    return torch.bfloat16


def show_autocast_dtypes(device):
    amp_dtype = pick_amp_dtype(device.type)
    a = torch.randn(64, 64, device=device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype):
        m = a @ a
        s = F.softmax(m, dim=-1)
        n = F.layer_norm(m, (64,))
    print(f"{'operation':<18} {'dtype':<16}")
    for name, dtype in (
        ("input", a.dtype), ("matmul", m.dtype),
        ("softmax", s.dtype), ("layer_norm", n.dtype),
        ("chosen amp", amp_dtype),
    ):
        print(f"{name:<18} {str(dtype):<16}")


def train_steps(model, train, config, device, amp_dtype, use_amp, steps,
                batch_size, generator):
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    use_scaler = (use_amp and amp_dtype == torch.float16
                  and device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
    name = str(amp_dtype).removeprefix("torch.") if use_amp else "float32"
    print("scaler: on" if use_scaler else
          f"scaler: off ({name} on {device.type})")
    losses = []
    for step in range(steps):
        x, y = get_batch(train, batch_size, config.block_size, generator)
        x, y = x.to(device), y.to(device)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            logits = model(x)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), y.view(-1)
            )
        if step == 0:
            print(f"logits dtype: {logits.dtype} | loss dtype: {loss.dtype}")
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        losses.append(loss.item())
    return losses


def main():
    set_seed(0)
    device = get_device()
    amp_dtype = pick_amp_dtype(device.type)
    print(f"amp dtype for {device.type}: {amp_dtype}")
    show_autocast_dtypes(device)
    _, train, _ = load_stream("en_char", "train")
    config = make_config()
    for dtype in (amp_dtype, torch.float16):
        set_seed(0)
        model = GPT(config).to(device)
        losses = train_steps(
            model, train, config, device, dtype, True, 20, 16,
            torch.Generator().manual_seed(0),
        )
        print(
            f"{dtype}: first {losses[0]:.4f} | last {losses[-1]:.4f}"
            f" | finite: {all(math.isfinite(loss) for loss in losses)}"
        )


if __name__ == "__main__":
    main()
