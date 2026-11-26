import unicodedata

from s03_tokenizers.l03_char_tokenizer import (
    decode,
    load_nsmc_reviews,
)
from s03_tokenizers.l04_special_tokens import (
    SPECIALS,
    build_vocab,
    encode,
)


def to_jamo(text):
    return unicodedata.normalize("NFD", text)


def from_jamo(text):
    return unicodedata.normalize("NFC", text)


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

    sample = "정말 재밌다"
    assert unicodedata.is_normalized("NFC", sample)
    restored = from_jamo(to_jamo(sample))
    print(f"\nSample: {sample}")
    print(f"Restored: {restored}")
    print(f"Normalization round trip matches: {restored == sample}")

    ids = encode(to_jamo(sample), jamo_stoi)
    back = from_jamo(decode(ids, jamo_itos))
    print(f"Encoded: {ids}")
    print(f"Decoded and restored: {back}")
    print(f"Contains <UNK>: {jamo_stoi['<UNK>'] in ids}")
    print(f"Encoding round trip matches: {back == sample}")

    review = next(review for review in reviews if len(review) >= 20)
    syllable_count = len(encode(review, syllable_stoi))
    jamo_count = len(encode(to_jamo(review), jamo_stoi))
    print(f"\nReview: {review}")
    print(f"Syllable tokens: {syllable_count:,}")
    print(f"Jamo tokens: {jamo_count:,}")
    print(f"Jamo/syllable ratio: {jamo_count / syllable_count:.2f}")

    total_syllable_tokens = len(encode(train_text, syllable_stoi))
    total_jamo_tokens = len(encode(jamo_text, jamo_stoi))
    ratio = total_jamo_tokens / total_syllable_tokens
    print("\nWhole NSMC train text:")
    print(f"Total syllable tokens: {total_syllable_tokens:,}")
    print(f"Total jamo tokens: {total_jamo_tokens:,}")
    print(f"Jamo/syllable ratio: {ratio:.2f}")

    block_size = 64
    print(f"\nContext window: {block_size} tokens")
    print(f"Syllable original characters per window: {block_size}")
    print(f"Jamo original characters per window: {block_size / ratio:.1f}")


if __name__ == "__main__":
    main()
