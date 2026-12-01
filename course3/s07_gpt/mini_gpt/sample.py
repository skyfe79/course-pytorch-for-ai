import argparse
import re
from pathlib import Path

import torch

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import generate
from s07_gpt.mini_gpt.config import ModelConfig, load_tokenizer
from s07_gpt.mini_gpt.model import GPT


BEST_PATH = Path("checkpoints/s07_gpt/mini_gpt/gpt_best.pt")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt", type=str, default="ROMEO:")
    parser.add_argument("--length", type=int, default=500)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.length < 1:
        parser.error("--length must be at least 1")
    if not args.temperature > 0:
        parser.error("--temperature must be positive")
    if args.top_k < 0:
        parser.error("--top-k must be nonnegative")
    return args


def words(text):
    return [
        word.lower().strip("'") for word in re.findall(r"[A-Za-z']+", text)
        if word.strip("'")
    ]


def training_words():
    text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    return set(words(text))


def unknown_words(text, known):
    return [word for word in words(text) if word not in known]


def main():
    args = parse_args()
    device = get_device()
    set_seed(args.seed)
    ckpt = torch.load(BEST_PATH, map_location=device)
    config = ModelConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = load_tokenizer()
    top_k = args.top_k or None
    print(
        f"prompt {args.prompt!r} | length {args.length} | "
        f"temperature {args.temperature} | top_k {top_k} | seed {args.seed}"
    )
    idx = torch.tensor(
        [tok.encode(args.prompt or "\n")], dtype=torch.long, device=device
    )
    generator = torch.Generator(device=device).manual_seed(args.seed)
    out = generate(
        model, idx, args.length, config.block_size,
        temperature=args.temperature, top_k=top_k, generator=generator,
    )
    print()
    print(tok.decode(out[0].tolist()))
    print()
    text = tok.decode(out[0, idx.size(1):].tolist())
    unknown = unknown_words(text, training_words())
    print(f"words: {len(words(text))} | not in training text: {len(unknown)}")
    if unknown:
        print("unknown: " + ", ".join(list(dict.fromkeys(unknown))[:15]))


if __name__ == "__main__":
    main()
