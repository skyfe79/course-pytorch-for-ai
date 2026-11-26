import csv
import unicodedata
from pathlib import Path


def units(text, kind):
    if kind == "char":
        return list(text)
    if kind == "word":
        return text.split()
    if kind == "byte":
        return list(text.encode("utf-8"))
    if kind == "jamo":
        return list(unicodedata.normalize("NFD", text))
    raise ValueError(f"Unknown unit: {kind}")


def stats(lines, kind):
    vocab = set()
    total = 0
    for line in lines:
        tokens = units(line, kind)
        vocab.update(tokens)
        total += len(tokens)
    return len(vocab), total / len(lines)


def load_nsmc(split):
    path = Path(f"data/nsmc_{split}.tsv")
    with path.open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        return [row[1] for row in rows]


def load_shakespeare(split):
    text = Path(f"data/shakespeare_{split}.txt").read_text(
        encoding="utf-8"
    )
    return [line for line in text.splitlines(keepends=True) if line.strip()]


def report(name, lines, kinds):
    print(f"\n{name} (documents: {len(lines):,})")
    print(f"{'unit':<8} {'vocab size':>12} {'avg tokens/doc':>16}")
    results = {}
    for kind in kinds:
        vocab_size, average = stats(lines, kind)
        results[kind] = (vocab_size, average)
        print(f"{kind:<8} {vocab_size:>12,} {average:>16.2f}")
    return results


def report_oov(name, train, val):
    vocab = {word for line in train for word in units(line, "word")}
    unseen = set()
    oov = 0
    total = 0
    for line in val:
        for word in units(line, "word"):
            total += 1
            if word not in vocab:
                oov += 1
                unseen.add(word)
    print(f"\n{name} word OOV (validation)")
    print(f"OOV tokens: {oov:,} / {total:,} ({100 * oov / total:.2f}%)")
    print(f"Distinct unseen words: {len(unseen):,}")


def main():
    shakespeare_train = load_shakespeare("train")
    shakespeare_val = load_shakespeare("val")
    nsmc_train = load_nsmc("train")
    nsmc_val = load_nsmc("val")

    report(
        "Tiny Shakespeare train", shakespeare_train, ("char", "word", "byte")
    )
    korean = report(
        "NSMC train (char = syllable)",
        nsmc_train,
        ("char", "word", "byte", "jamo"),
    )
    ratio = korean["jamo"][1] / korean["char"][1]
    print(f"NSMC jamo/char average length ratio: {ratio:.2f}")

    report_oov("Tiny Shakespeare", shakespeare_train, shakespeare_val)
    report_oov("NSMC", nsmc_train, nsmc_val)


if __name__ == "__main__":
    main()
