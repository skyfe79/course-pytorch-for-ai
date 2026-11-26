import csv
import unicodedata
from pathlib import Path

from s03_tokenizers.workbench.build import load_tokenizers
from s03_tokenizers.workbench.normalize import normalize


def load_validation_texts():
    english = Path("data/shakespeare_val.txt").read_text(encoding="utf-8")
    with Path("data/nsmc_val.tsv").open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f, delimiter="\t", quoting=csv.QUOTE_NONE)
        next(rows)
        reviews = [row[1] for row in rows]
    return english, reviews


def select_samples(tok, texts, limit=3):
    samples = []
    for text in texts:
        text = normalize(text)
        if not 10 <= len(text) <= 80:
            continue
        if all(unit in tok.stoi for unit in tok.units(text)):
            samples.append(text)
        if len(samples) == limit:
            break
    assert len(samples) == limit
    return samples


def check_roundtrip(tokenizers):
    english, reviews = load_validation_texts()
    for name, tok in tokenizers.items():
        texts = english.splitlines() if name == "en_char" else reviews
        samples = select_samples(tok, texts)
        for text in samples:
            assert tok.decode(tok.encode(text)) == text
        normalization = ""
        if name != "en_char":
            for text in samples:
                nfd_text = unicodedata.normalize("NFD", text)
                assert nfd_text != text
                assert normalize(nfd_text) == text
                assert tok.decode(tok.encode(normalize(nfd_text))) == text
            normalization = ", NFD -> NFC ok"
        print(
            f"{name}: checked={len(samples)}, ok{normalization}; "
            f"sample={samples[0]!r}"
        )


def check_unknown(tokenizers):
    emoji = "😀"
    for name, tok in tokenizers.items():
        assert all(unit not in tok.stoi for unit in tok.units(emoji))
        ids = tok.encode(emoji)
        assert ids == [tok.unk_id]
        assert tok.decode(ids) == "<UNK>"
        print(f"{name}: emoji={emoji}, ids={ids}, decoded={tok.decode(ids)}")


def main():
    tokenizers = load_tokenizers()
    check_roundtrip(tokenizers)
    check_unknown(tokenizers)


if __name__ == "__main__":
    main()
