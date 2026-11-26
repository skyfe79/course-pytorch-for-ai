import unicodedata

from s03_tokenizers.l03_char_tokenizer import (
    load_nsmc_reviews,
)
from s03_tokenizers.l04_special_tokens import (
    SPECIALS,
    build_vocab,
)


def to_jamo(text):
    return unicodedata.normalize("NFD", text)


def main():
    syllable = "한"
    decomposed = to_jamo(syllable)
    print(
        f"Syllable {syllable!r}: code points {len(syllable)} -> "
        f"{len(decomposed)}"
    )
    characters = ", ".join(
        f"{ch!r} (U+{ord(ch):04X})" for ch in decomposed
    )
    print(f"NFD: {characters}")

    reviews = load_nsmc_reviews("train")
    train_text = "".join(reviews)
    jamo_text = to_jamo(train_text)
    syllable_stoi, syllable_itos = build_vocab(train_text)
    jamo_stoi, jamo_itos = build_vocab(jamo_text)

    for name, itos in [("Syllable", syllable_itos), ("Jamo", jamo_itos)]:
        observed_count = len(itos) - len(SPECIALS)
        print(f"\n{name} train vocabulary")
        print(f"Observed characters: {observed_count:,}")
        print(f"Vocabulary size: {len(itos):,} = {observed_count:,} + 4")

    print("\nCompatibility jamo:")
    for ch in ("ㅋ", "ㅠ"):
        print(
            f"{ch!r} (U+{ord(ch):04X}): "
            f"NFD unchanged: {to_jamo(ch) == ch}, "
            f"in vocabulary: {ch in jamo_stoi}, ID: {jamo_stoi[ch]}"
        )
    initial = to_jamo("크")[0]
    print(
        f"Distinct entries: 'ㅋ' (U+314B) ID: {jamo_stoi['ㅋ']} | "
        f"{initial!r} (U+{ord(initial):04X}) ID: {jamo_stoi[initial]}; "
        f"different IDs: {jamo_stoi['ㅋ'] != jamo_stoi[initial]}"
    )


if __name__ == "__main__":
    main()
