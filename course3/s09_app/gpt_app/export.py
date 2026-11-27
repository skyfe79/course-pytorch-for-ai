from pathlib import Path

import torch

from s03_tokenizers.workbench.build import VOCAB_DIR
from s08_speed.l06_kv_cache import BEST_PATH
from s09_app.gpt_app.train_ko import best_path, resume_path


INFER_PATHS = {
    "en": Path("checkpoints/s09_app/gpt_app/infer_en.pt"),
    "ko": Path("checkpoints/s09_app/gpt_app/infer_ko.pt"),
}
EXPORTS = {
    "en": {
        "best": BEST_PATH,
        "tokenizer": VOCAB_DIR / "en_char.json",
        "uses_bos_eos": False,
        "out": INFER_PATHS["en"],
        "resume": Path("checkpoints/resume/s07_gpt/mini_gpt/gpt_last.pt"),
        "train": "s07_gpt.mini_gpt.train",
    },
    "ko": {
        "best": best_path("ko_syllable"),
        "tokenizer": VOCAB_DIR / "ko_syllable.json",
        "uses_bos_eos": True,
        "out": INFER_PATHS["ko"],
        "resume": resume_path("ko_syllable"),
        "train": "s09_app.gpt_app.train_ko --tokenizer syllable",
    },
}


def export_checkpoint(
    train_ckpt_path, tokenizer_path, out_path, uses_bos_eos,
):
    ckpt = torch.load(train_ckpt_path, map_location="cpu")
    exported = {
        "config": dict(ckpt["config"]),
        "model_state_dict": {
            name: tensor.cpu() for name, tensor in ckpt["model"].items()
        },
        "tokenizer_path": Path(tokenizer_path).as_posix(),
        "uses_bos_eos": bool(uses_bos_eos),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(exported, out_path)
    return out_path


def main():
    for row in EXPORTS.values():
        if not row["best"].exists():
            print(
                "Missing checkpoint. Train first: uv run python -m "
                f"{row['train']}"
            )
            return
    for name, row in EXPORTS.items():
        out_path = export_checkpoint(
            row["best"], row["tokenizer"], row["out"], row["uses_bos_eos"],
        )
        source = torch.load(row["best"], map_location="cpu")
        loaded = torch.load(out_path)
        print(f"{name}: {list(source)} -> {list(loaded)}")
        print(
            f"  resume {row['resume'].stat().st_size / 1_000_000:.2f} MB"
            f" | best {row['best'].stat().st_size / 1_000_000:.2f} MB"
            f" | inference {out_path.stat().st_size / 1_000_000:.2f} MB"
        )
        print(f"  loaded {out_path} with defaults: {list(loaded)}")


if __name__ == "__main__":
    main()
