import gc
from dataclasses import asdict
from functools import cache

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s07_gpt.mini_gpt.config import ModelConfig, TrainConfig
from s07_gpt.mini_gpt.model import GPT


MEMORY_GB = 16


@cache
def vocab_sizes():
    return {name: len(tok) for name, tok in load_tokenizers().items()}


def syllable_config():
    return ModelConfig(vocab_size=vocab_sizes()["ko_syllable"])


def jamo_config():
    return ModelConfig(vocab_size=vocab_sizes()["ko_jamo"])


def build_model(config, tie=True):
    model = GPT(config)
    if not tie:
        model.lm_head.weight = nn.Parameter(
            model.tok_emb.weight.detach().clone()
        )
    return model


def count_params(config, tie=True):
    model = build_model(config, tie)
    token_ids = {id(p) for p in model.tok_emb.parameters()}
    parts = {
        "token embedding": sum(p.numel() for p in model.tok_emb.parameters()),
        "position embedding": sum(
            p.numel() for p in model.pos_emb.parameters()
        ),
        "blocks": sum(p.numel() for p in model.blocks.parameters()),
        "final norm": sum(p.numel() for p in model.ln_f.parameters()),
        "output": sum(
            p.numel() for p in model.lm_head.parameters()
            if id(p) not in token_ids
        ),
    }
    total = sum(p.numel() for p in model.parameters())
    assert sum(parts.values()) == total
    parts["total"] = total
    return parts


def print_params(name, config):
    tied = count_params(config)
    untied = count_params(config, tie=False)
    print(f"{name} parameters")
    print(f"{'part':<20} {'tied':>12} {'untied':>12}")
    for part in tied:
        print(f"{part:<20} {tied[part]:>12,} {untied[part]:>12,}")
    saved = untied["total"] - tied["total"]
    expected = config.vocab_size * config.d_model
    print(f"saved by tying: {saved:,}")
    print(f"vocab_size * d_model: {expected:,}")
    assert saved == expected
    for label, counts in (("tied", tied), ("untied", untied)):
        vocab = counts["token embedding"] + counts["output"]
        share = vocab / counts["total"] * 100
        print(f"token embedding + output ({label}): {share:.1f}%")


def estimate_memory_gb(num_params, measured_activation_gb):
    fixed = num_params * 16 / 1e9
    return fixed, fixed + measured_activation_gb


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def read_memory(device):
    if device.type == "mps":
        return torch.mps.current_allocated_memory()
    if device.type == "cuda":
        return torch.cuda.memory_allocated()
    return None


def empty_cache(device):
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def random_batch(config, batch_size, device):
    shape = (batch_size, config.block_size)
    x = torch.randint(config.vocab_size, shape, device=device)
    y = torch.randint(config.vocab_size, shape, device=device)
    return x, y


def measure_activation_gb(config, batch_size, device):
    set_seed(0)
    model = build_model(config).to(device)
    x, y = random_batch(config, batch_size, device)
    sync(device)
    before = read_memory(device)
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, config.vocab_size), y.reshape(-1)
    )
    sync(device)
    activation = (read_memory(device) - before) / 1e9
    del model, x, y, logits, loss
    empty_cache(device)
    return activation


def measure_step_gb(config, batch_size, device):
    set_seed(0)
    model = build_model(config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4)
    x, y = random_batch(config, batch_size, device)
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, config.vocab_size), y.reshape(-1)
    )
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=False)
    del x, y, logits, loss
    x, y = random_batch(config, batch_size, device)
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, config.vocab_size), y.reshape(-1)
    )
    sync(device)
    measured = read_memory(device) / 1e9
    del optimizer, model, x, y, logits, loss
    empty_cache(device)
    return measured


def main():
    syllable = syllable_config()
    jamo = jamo_config()
    print(f"syllable: {syllable}")
    print(f"jamo: {jamo}")
    first, second = asdict(syllable), asdict(jamo)
    differs = [key for key in first if first[key] != second[key]]
    print(f"differs: {differs}")
    configs = (("syllable", syllable), ("jamo", jamo))
    for name, config in configs:
        print()
        print_params(name, config)
    print()
    batch_size = TrainConfig().batch_size
    print(
        f"memory (FP32, micro-batch {batch_size}, "
        f"length {syllable.block_size})"
    )
    device = get_device()
    if read_memory(device) is None:
        print("Memory measurement needs a GPU device.")
        return
    print(
        f"{'model':<10} {'params':>11} {'fixed GB':>9} "
        f"{'act GB':>7} {'estimate':>9} {'measured':>9} "
        f"{f'of {MEMORY_GB} GB':>9} {'ratio':>6}"
    )
    fits = {}
    for name, config in configs:
        num_params = count_params(config)["total"]
        activation = measure_activation_gb(config, batch_size, device)
        fixed, estimate = estimate_memory_gb(num_params, activation)
        measured = measure_step_gb(config, batch_size, device)
        share = estimate / MEMORY_GB * 100
        print(
            f"{name:<10} {num_params:>11,} {fixed:>9.3f} "
            f"{activation:>7.3f} {estimate:>9.3f} {measured:>9.3f} "
            f"{share:>8.1f}% {measured / estimate:>6.2f}"
        )
        fits[name] = max(estimate, measured) <= MEMORY_GB
    for name, fits_memory in fits.items():
        print(f"{name} fits in {MEMORY_GB} GB: {fits_memory}")
    assert all(fits.values())


if __name__ == "__main__":
    main()
