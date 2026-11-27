import math
from dataclasses import replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch
from s07_gpt.mini_gpt.config import TrainConfig
from s07_gpt.mini_gpt.model import GPT
from s09_app.gpt_app.config import jamo_config, syllable_config
from s09_app.gpt_app.ko_data import load_jamo_streams, load_syllable_streams


INIT_LOSS_TOL = 0.1
OVERFIT_BATCH_SIZE = 4
OVERFIT_BLOCK_SIZE = 256
OVERFIT_LR = 3e-4
OVERFIT_STEPS = 240
OVERFIT_LOG_EVERY = 40
OVERFIT_THRESHOLD = 0.1


def test_shapes(model, ids, config):
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(
        ids, TrainConfig().batch_size, config.block_size, generator
    )
    assert x.shape == y.shape
    assert (x[:, 1:] == y[:, :-1]).all()
    model.eval()
    with torch.no_grad():
        logits = model(x)
    assert logits.shape == (*x.shape, config.vocab_size)
    print(f"input shape: {tuple(x.shape)}")
    print(f"target shape: {tuple(y.shape)}")
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"V: {config.vocab_size:,}")
    print("shapes passed")


def batch_loss(model, x, y):
    logits = model(x)
    return F.cross_entropy(
        logits.view(-1, logits.size(-1)), y.view(-1)
    )


def check_initial_loss(model, ids, config):
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(
        ids, TrainConfig().batch_size, config.block_size, generator
    )
    model.eval()
    with torch.no_grad():
        loss = batch_loss(model, x, y).item()
    expected = math.log(config.vocab_size)
    print(f"initial loss: {loss:.4f}")
    print(f"ln(V): {expected:.4f}")
    print(f"loss - ln(V): {loss - expected:+.4f}")
    assert abs(loss - expected) < INIT_LOSS_TOL
    print("initial loss passed")


def large_init_loss(config, ids):
    set_seed(0)
    model = GPT(config)
    assert model.lm_head.weight is model.tok_emb.weight
    nn.init.normal_(model.tok_emb.weight, std=1.0)
    model.eval()
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(
        ids, TrainConfig().batch_size, config.block_size, generator
    )
    with torch.no_grad():
        loss = batch_loss(model, x, y).item()
    expected = math.log(config.vocab_size)
    print(f"large init loss: {loss:.4f} | ln(V): {expected:.4f}")
    try:
        assert abs(loss - expected) < INIT_LOSS_TOL
    except AssertionError:
        print("expected failure: large init loss is far from ln(V)")
    else:
        raise AssertionError("Large init unexpectedly met the tolerance")


def overfit_one_batch(config, ids, device):
    set_seed(0)
    model = GPT(replace(config, dropout=0.0)).to(device)
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(
        ids, OVERFIT_BATCH_SIZE, OVERFIT_BLOCK_SIZE, generator
    )
    x, y = x.to(device), y.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=OVERFIT_LR)
    print(
        f"overfit batch: {OVERFIT_BATCH_SIZE} x {OVERFIT_BLOCK_SIZE}"
        f" | lr: {OVERFIT_LR:g} | steps: {OVERFIT_STEPS}"
    )
    print("step | loss")
    for step in range(OVERFIT_STEPS):
        loss = batch_loss(model, x, y)
        if step % OVERFIT_LOG_EVERY == 0:
            print(f"{step:>4} | {loss.item():.4f}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    model.eval()
    with torch.no_grad():
        final_loss = batch_loss(model, x, y).item()
    print(f"final loss: {final_loss:.4f}")
    assert final_loss < OVERFIT_THRESHOLD
    print("overfit passed")


def main():
    device = get_device()
    passed = []
    specs = (
        ("ko_syllable", syllable_config, load_syllable_streams),
        ("ko_jamo", jamo_config, load_jamo_streams),
    )
    for name, make_config, load_streams in specs:
        _, val_ids, vocab_size = load_streams()
        config = make_config()
        assert config.vocab_size == vocab_size
        print(f"\n{name} | V {config.vocab_size:,}")
        set_seed(0)
        model = GPT(config)
        model.eval()
        test_shapes(model, val_ids, config)
        check_initial_loss(model, val_ids, config)
        large_init_loss(config, val_ids)
        del model
        overfit_one_batch(config, val_ids, device)
        passed.append(name)
    print()
    for name in passed:
        print(f"{name} | shapes / init loss / overfit all passed")


if __name__ == "__main__":
    main()
