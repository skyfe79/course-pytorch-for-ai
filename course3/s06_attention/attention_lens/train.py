from pathlib import Path
from time import perf_counter

import torch
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s06_attention.attention_lens.model import OneLayerAttention
from s06_attention.attention_lens.task import (
    N_VALUES,
    TRAIN_SEED,
    VOCAB_SIZE,
    make_batch,
    make_holdout,
)


N_STEPS = 1500
BATCH_SIZE = 128
LEARNING_RATE = 3e-3
LOG_INTERVAL = 500
D_MODEL = 32
N_HEADS = 4
CHECKPOINT_PATH = Path(
    "checkpoints/s06_attention/attention_lens/one_layer_attention.pt"
)


@torch.no_grad()
def evaluate(model, x, y, device):
    was_training = model.training
    model.eval()
    logits = model(x.to(device))[:, -1]
    accuracy = (logits.argmax(dim=-1) == y.to(device)).float().mean().item()
    model.train(was_training)
    return accuracy


def load_model(path=CHECKPOINT_PATH):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = OneLayerAttention(**checkpoint["config"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


def main():
    set_seed(TRAIN_SEED)
    device = get_device()
    generator = torch.Generator(device="cpu").manual_seed(TRAIN_SEED)
    config = {
        "vocab_size": VOCAB_SIZE,
        "n_out": N_VALUES,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
    }
    model = OneLayerAttention(**config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    holdout_x, holdout_y, _ = make_holdout()
    chance = 1 / N_VALUES
    before = evaluate(model, holdout_x, holdout_y, device)
    print(f"chance: {chance:.3f}")
    print(
        f"before holdout accuracy: {before:.4f}, "
        f"accuracy / chance: {before / chance:.2f}x"
    )
    print("step  loss")
    model.train()
    start = perf_counter()
    for step in range(1, N_STEPS + 1):
        x, y, _ = make_batch(BATCH_SIZE, generator)
        logits = model(x.to(device))[:, -1]
        loss = F.cross_entropy(logits, y.to(device))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % LOG_INTERVAL == 0:
            print(f"{step:4d}  {loss.item():.4f}")
    elapsed = perf_counter() - start
    after = evaluate(model, holdout_x, holdout_y, device)
    print(f"training seconds: {elapsed:.2f}")
    print(
        f"after holdout accuracy: {after:.4f}, "
        f"accuracy / chance: {after / chance:.2f}x"
    )
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    state_dict = {
        key: value.cpu() for key, value in model.state_dict().items()
    }
    torch.save({"config": config, "model": state_dict}, CHECKPOINT_PATH)
    print(f"saved: {CHECKPOINT_PATH}")


if __name__ == "__main__":
    main()
