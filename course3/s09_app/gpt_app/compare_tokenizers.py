import torch

from common.device import get_device
from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.lm_harness.lm_tools import evaluate_bpc
from s07_gpt.mini_gpt.config import ModelConfig
from s07_gpt.mini_gpt.model import GPT
from s09_app.gpt_app.ko_data import build_stream, load_reviews
from s09_app.gpt_app.train_ko import best_path


MODEL_NAMES = ("ko_syllable", "ko_jamo")


def load_best(name):
    path = best_path(name)
    if not path.exists():
        return None
    ckpt = torch.load(path, map_location="cpu")
    model = GPT(ModelConfig(**ckpt["config"]))
    model.load_state_dict(ckpt["model"])
    model.eval()
    tok = load_tokenizers()[name]
    print(f"{name}: checkpoint step {ckpt['step']}")
    return model, tok, ckpt


def common_reviews(reviews, tokenizers):
    kept = [
        review for review in reviews
        if all(
            tok.unk_id not in tok.encode(review)
            for tok in tokenizers.values()
        )
    ]
    excluded = len(reviews) - len(kept)
    share = 100 * excluded / len(reviews) if reviews else 0.0
    print(
        f"Val reviews: {len(reviews)} | kept: {len(kept)}"
        f" | excluded: {excluded} ({share:.2f}%)"
    )
    return kept


def main():
    set_seed(0)
    loaded = {}
    for name in MODEL_NAMES:
        result = load_best(name)
        if result is None:
            tokenizer = name.removeprefix("ko_")
            print(
                "Missing checkpoint. Run: uv run python -m "
                f"s09_app.gpt_app.train_ko --tokenizer {tokenizer}"
            )
            return
        loaded[name] = result
    tokenizers = {name: result[1] for name, result in loaded.items()}
    reviews = common_reviews(load_reviews("val"), tokenizers)
    if not reviews:
        print("No common validation reviews.")
        return
    n_chars = sum(len(review) + 1 for review in reviews)
    device = get_device()
    print(
        f"{'model':<12} | {'tokens':>8} | {'chars':>8} | {'BPC':>7}"
        f" | {'chars/token':>11} | {'chars/256':>9}"
    )
    for name, (model, tok, _) in loaded.items():
        model.to(device)
        stream = torch.tensor(build_stream(reviews, tok), dtype=torch.long)
        block_size = model.config.block_size
        bpc = evaluate_bpc(
            model, stream.to(device), block_size, n_chars,
            bos_id=tok.bos_id,
        )
        chars_per_token = n_chars / len(stream)
        chars_per_window = chars_per_token * block_size
        print(
            f"{name:<12} | {len(stream):>8} | {n_chars:>8} | {bpc:>7.4f}"
            f" | {chars_per_token:>11.4f} | {chars_per_window:>9.1f}"
        )


if __name__ == "__main__":
    main()
