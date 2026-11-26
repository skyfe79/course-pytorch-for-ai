import csv
import json
from pathlib import Path


def build_vocab(train_text):
    chars = sorted(set(train_text))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = chars
    return stoi, itos


def load_shakespeare_text(split):
    return Path(f"data/shakespeare_{split}.txt").read_text(encoding="utf-8")


def load_nsmc_reviews(split):
    path = Path(f"data/nsmc_{split}.tsv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return [row[1] for row in rows]


def encode(text, stoi):
    return [stoi[ch] for ch in text]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def save_vocab(itos, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(itos, f, ensure_ascii=False)


def load_vocab(path):
    with Path(path).open(encoding="utf-8") as f:
        itos = json.load(f)
    stoi = {ch: i for i, ch in enumerate(itos)}
    return stoi, itos


def main():
    shakespeare_train_text = load_shakespeare_text("train")
    nsmc_train_text = "".join(load_nsmc_reviews("train"))
    shakespeare_stoi, shakespeare_itos = build_vocab(shakespeare_train_text)
    nsmc_stoi, nsmc_itos = build_vocab(nsmc_train_text)

    corpora = [
        ("Tiny Shakespeare", shakespeare_stoi, shakespeare_itos),
        ("NSMC", nsmc_stoi, nsmc_itos),
    ]
    for name, stoi, itos in corpora:
        print(f"\n{name} train vocabulary size: {len(itos):,}")
        for ch in itos[:10]:
            print(f"{repr(ch)} -> {stoi[ch]}")

    sentences = ["First Citizen:", "정말 재밌다"]
    for (name, stoi, itos), sentence in zip(corpora, sentences):
        ids = encode(sentence, stoi)
        decoded = decode(ids, itos)
        print(f"\n{name} sentence: {sentence}")
        print(f"Encoded: {ids}")
        print(f"Decoded: {decoded}")
        print(f"Round trip matches: {decoded == sentence}")

    output_dir = Path("outputs/s03_tokenizers")
    paths = [
        output_dir / "l03_shakespeare_vocab.json",
        output_dir / "l03_nsmc_vocab.json",
    ]
    for (_, _, itos), path in zip(corpora, paths):
        save_vocab(itos, path)

    raw_text = paths[1].read_text(encoding="utf-8")
    print(f"\nNSMC JSON first 60 characters: {raw_text[:60]}")
    hangul_start = raw_text.index("가")
    print(f"NSMC JSON Hangul: {raw_text[hangul_start:hangul_start + 60]}")

    for (name, stoi, itos), path in zip(corpora, paths):
        loaded_stoi, loaded_itos = load_vocab(path)
        print(f"\n{name} loaded itos matches: {loaded_itos == itos}")
        print(f"{name} loaded stoi matches: {loaded_stoi == stoi}")


if __name__ == "__main__":
    main()
