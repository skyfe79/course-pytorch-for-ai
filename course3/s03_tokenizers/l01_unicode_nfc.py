import unicodedata
from pathlib import Path


def code_points(text):
    return [f"U+{ord(character):04X}" for character in text]


def describe(label, text):
    points = ", ".join(code_points(text))
    byte_count = len(text.encode("utf-8"))
    print(f"{label}  len={len(text)}  [{points}]  utf-8={byte_count} bytes")


def demo_forms():
    describe("ASCII", "A")
    for syllable in ("한", "하"):
        nfc = unicodedata.normalize("NFC", syllable)
        nfd = unicodedata.normalize("NFD", syllable)
        print(f"syllable={syllable}")
        describe("NFC", nfc)
        describe("NFD", nfd)
        print(f"NFC == NFD: {nfc == nfd}")

    describe("jamo", "ㅋ")
    unchanged = unicodedata.normalize("NFD", "ㅋ") == "ㅋ"
    print(f"NFD(ㅋ) == ㅋ: {unchanged}")


def normalize_corpus(text):
    return unicodedata.normalize("NFC", text)


def is_clean(text):
    return unicodedata.is_normalized("NFC", text)


def demo_mixed_forms():
    words = ["한글", unicodedata.normalize("NFD", "한글")]
    print(f"word 1: {words[0]}")
    print(f"word 2: {words[1]}")
    print(f"unique words before: {len(set(words))}")
    normalized_words = [normalize_corpus(word) for word in words]
    print(f"unique words after: {len(set(normalized_words))}")

    mixed = " ".join(words)
    normalized = normalize_corpus(mixed)
    print(f"mixed NFC: {is_clean(mixed)}")
    print(f"normalized NFC: {is_clean(normalized)}")
    print(f"unique characters before: {len(set(mixed))}")
    print(f"unique characters after: {len(set(normalized))}")


def demo_corpus():
    corpus = Path("data/nsmc_train.tsv").read_text(encoding="utf-8")
    print(f"NSMC NFC: {is_clean(corpus)}")
    print(f"NSMC characters: {len(corpus)}")
    print(f"NSMC utf-8 bytes: {len(corpus.encode('utf-8'))}")

    shakespeare = Path("data/shakespeare_train.txt").read_text(
        encoding="utf-8"
    )
    print(f"Shakespeare characters: {len(shakespeare)}")
    print(f"Shakespeare utf-8 bytes: {len(shakespeare.encode('utf-8'))}")


if __name__ == "__main__":
    demo_forms()
    demo_mixed_forms()
    demo_corpus()
