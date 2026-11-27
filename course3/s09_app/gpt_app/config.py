from dataclasses import asdict
from functools import cache

import torch.nn as nn

from s03_tokenizers.workbench.build import load_tokenizers
from s07_gpt.mini_gpt.config import ModelConfig, TrainConfig
from s07_gpt.mini_gpt.model import GPT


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


def main():
    syllable = syllable_config()
    jamo = jamo_config()
    print(f"syllable: {syllable}")
    print(f"jamo: {jamo}")
    first, second = asdict(syllable), asdict(jamo)
    differs = [key for key in first if first[key] != second[key]]
    print(f"differs: {differs}")
    for name, config in (("syllable", syllable), ("jamo", jamo)):
        print()
        print_params(name, config)


if __name__ == "__main__":
    main()
