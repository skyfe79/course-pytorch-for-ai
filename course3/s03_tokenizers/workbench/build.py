import csv
from pathlib import Path

from s03_tokenizers.workbench.char_tokenizer import SPECIALS, CharTokenizer
from s03_tokenizers.workbench.jamo_tokenizer import JamoTokenizer


VOCAB_DIR = Path("s03_tokenizers/workbench/vocab")


def load_shakespeare_train_text():
    return Path("data/shakespeare_train.txt").read_text(encoding="utf-8")


def load_nsmc_train_text():
    with Path("data/nsmc_train.tsv").open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return "".join(row[1] for row in rows)


def build_all():
    english_text = load_shakespeare_train_text()
    korean_text = load_nsmc_train_text()
    specs = [
        ("en_char", CharTokenizer, english_text),
        ("ko_syllable", CharTokenizer, korean_text),
        ("ko_jamo", JamoTokenizer, korean_text),
    ]
    tokenizers = {}
    for name, cls, text in specs:
        tok = cls.from_text(text)
        path = VOCAB_DIR / f"{name}.json"
        tok.save(path)
        tokenizers[name] = tok
        print(f"Built {name}: size={len(tok)}, path={path}")
    return tokenizers


def load_tokenizers():
    return {
        "en_char": CharTokenizer.load(VOCAB_DIR / "en_char.json"),
        "ko_syllable": CharTokenizer.load(VOCAB_DIR / "ko_syllable.json"),
        "ko_jamo": JamoTokenizer.load(VOCAB_DIR / "ko_jamo.json"),
    }


def main():
    built = build_all()
    for name, tok in load_tokenizers().items():
        original = built[name]
        print(
            f"Reloaded {name}: size={len(tok)}, "
            f"size matches={len(tok) == len(original)}, "
            f"vocab matches={tok.vocab == original.vocab}"
        )
        special_ids = [tok.pad_id, tok.unk_id, tok.bos_id, tok.eos_id]
        print(f"Special IDs (PAD, UNK, BOS, EOS): {special_ids}")
        entries = tok.vocab[len(SPECIALS):len(SPECIALS) + 6]
        print(f"First ordinary entries: {entries}")


if __name__ == "__main__":
    main()
