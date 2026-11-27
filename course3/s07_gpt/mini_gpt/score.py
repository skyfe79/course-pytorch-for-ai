from pathlib import Path

import torch

from common.device import get_device
from s05_lm.lm_harness.lm_tools import evaluate_bpc
from s05_lm.lm_harness.scoreboard import (
    BLOCK_SIZE, CORPUS, SCOREBOARD, add_row, load_rows, print_table,
)
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import ModelConfig
from s07_gpt.mini_gpt.model import GPT


BEST_PATH = Path("checkpoints/s07_gpt/mini_gpt/gpt_best.pt")
MODEL_NAME = "mini_gpt"
UNIT = "en_char"


def main():
    device = get_device()
    rows = load_rows()
    bigram = next(
        (row for row in rows
         if row["model"] == "bigram" and row["unit"] == UNIT),
        None,
    )
    if bigram is None:
        raise SystemExit(
            "Run uv run python -m s05_lm.lm_harness.scoreboard first."
        )
    bigram_bpc = float(bigram["val_bpc"])
    print(f"bigram ({UNIT}) val bpc: {bigram['val_bpc']}")
    ckpt = torch.load(BEST_PATH, map_location=device)
    config = ModelConfig(**ckpt["config"])
    model = GPT(config).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(
        f"checkpoint: {BEST_PATH} (step {ckpt['step']}, "
        f"val bpc at save {ckpt['val_bpc']:.4f})"
    )
    _, val, n_chars = load_stream(UNIT, "val")
    bpc = evaluate_bpc(model, val.to(device), config.block_size, n_chars)
    print(f"mini_gpt ({UNIT}) val bpc: {bpc:.4f}")
    print(f"block size: bigram {BLOCK_SIZE}, mini_gpt {config.block_size}")
    rows = add_row(MODEL_NAME, CORPUS[UNIT], UNIT, bpc)
    print_table(rows)
    diff = bigram_bpc - bpc
    print(f"bigram - mini_gpt: {diff:.4f} bits per character")
    print(f"passed: {bpc < bigram_bpc}")
    print(f"Saved: {SCOREBOARD}")


if __name__ == "__main__":
    main()
