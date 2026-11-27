import torch

from common.device import get_device
from common.seed import set_seed
from s05_lm.lm_harness.bigram import BigramModel, train_bigram
from s05_lm.lm_harness.lm_tools import evaluate_bpc
from s05_lm.lm_harness.streams import load_stream
from s07_gpt.mini_gpt.config import load_tokenizer
from s08_speed.l06_kv_cache import BEST_PATH, load_model
from s09_app.gpt_app.compare_tokenizers import common_reviews, load_best
from s09_app.gpt_app.ko_data import build_stream, load_reviews


def load_models():
    if not BEST_PATH.exists():
        print(
            "Missing checkpoint. Train first: uv run python -m "
            "s07_gpt.mini_gpt.train"
        )
        return None
    model, _ = load_model()
    ckpt = torch.load(BEST_PATH, map_location="cpu")
    print(f"en_char: checkpoint step {ckpt['step']}")
    del ckpt
    loaded = {}
    for name in ("ko_syllable", "ko_jamo"):
        result = load_best(name)
        if result is None:
            tokenizer = name.removeprefix("ko_")
            print(
                "Missing checkpoint. Train first: uv run python -m "
                f"s09_app.gpt_app.train_ko --tokenizer {tokenizer}"
            )
            return None
        loaded[name] = result[:2]
    tokenizers = {name: tok for name, (_, tok) in loaded.items()}
    reviews = common_reviews(load_reviews("val"), tokenizers)
    if not reviews:
        print("No common validation reviews.")
        return None
    _, stream, n_chars = load_stream("en_char", "val")
    rows = {
        "en_char": {
            "model": model, "tok": load_tokenizer(), "val": stream,
            "n_chars": n_chars, "bos_id": None, "unit": "en_char",
        },
    }
    print("en_char: shakespeare val")
    n_chars = sum(len(review) + 1 for review in reviews)
    for name, (model, tok) in loaded.items():
        rows[name] = {
            "model": model, "tok": tok,
            "val": torch.tensor(build_stream(reviews, tok)),
            "n_chars": n_chars, "bos_id": tok.bos_id, "unit": name,
        }
        print(f"{name}: common val reviews kept {len(reviews)}")
    return rows


def bpc_row(row, device):
    model = row["model"].to(device)
    block_size = model.config.block_size
    model_bpc = evaluate_bpc(
        model, row["val"].to(device), block_size, row["n_chars"],
        bos_id=row["bos_id"],
    )
    model.cpu()
    tok, train, _ = load_stream(row["unit"], "train")
    bigram = BigramModel(train_bigram(train, len(tok)))
    bigram_bpc = evaluate_bpc(
        bigram, row["val"], block_size, row["n_chars"],
        bos_id=row["bos_id"],
    )
    return {
        "model_bpc": model_bpc, "bigram_bpc": bigram_bpc,
        "passed": model_bpc < bigram_bpc,
    }


def print_table(rows):
    print(
        f"{'model':<12} | {'val BPC':>7} | {'bigram BPC':>10} | {'pass':>4}"
    )
    for name, row in rows.items():
        passed = "yes" if row["passed"] else "no"
        print(
            f"{name:<12} | {row['model_bpc']:>7.4f} | "
            f"{row['bigram_bpc']:>10.4f} | {passed:>4}"
        )


def main():
    set_seed(0)
    rows = load_models()
    if rows is None:
        return
    device = get_device()
    for row in rows.values():
        row.update(bpc_row(row, device))
    print_table(rows)


if __name__ == "__main__":
    main()
