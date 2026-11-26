from torch import nn

from s03_tokenizers.l03_char_tokenizer import (
    load_nsmc_reviews,
    load_shakespeare_text,
)
from s03_tokenizers.l04_special_tokens import SPECIALS, build_vocab
from s03_tokenizers.l05_jamo import to_jamo


def vocab_sizes():
    english_text = load_shakespeare_text("train")
    korean_text = "".join(load_nsmc_reviews("train"))
    texts = {
        "English char": english_text,
        "Korean syllable": korean_text,
        "Korean jamo": to_jamo(korean_text),
    }
    sizes = {}
    for name, text in texts.items():
        _, itos = build_vocab(text)
        sizes[name] = len(itos)
    return sizes


def main():
    sizes = vocab_sizes()
    d = 128
    embedding_counts = {}
    print(f"Embedding dimension d: {d:,}")

    for name, V in sizes.items():
        observed = V - len(SPECIALS)
        print(f"\n{name} train vocabulary: {V:,} = {observed:,} + 4")
        emb = nn.Embedding(V, d)
        embedding_count = emb.weight.numel()
        embedding_counts[name] = embedding_count
        assert emb.weight.numel() == V * d
        print(
            f"Embedding weight shape: ({emb.weight.shape[0]:,}, "
            f"{emb.weight.shape[1]:,}), parameters: {embedding_count:,}"
        )

        head = nn.Linear(d, V)
        head_weight_count = head.weight.numel()
        bias_count = head.bias.numel()
        print(
            f"Linear weight shape: ({head.weight.shape[0]:,}, "
            f"{head.weight.shape[1]:,}), parameters: {head_weight_count:,}, "
            f"bias parameters: {bias_count:,}"
        )
        total = embedding_count + head_weight_count + bias_count
        print(f"Entrance + exit parameters: {total:,}")

    syllable_count = embedding_counts["Korean syllable"]
    english_count = embedding_counts["English char"]
    jamo_count = embedding_counts["Korean jamo"]
    print(
        "\nKorean syllable / English char embedding parameters: "
        f"{syllable_count / english_count:,.1f} times"
    )
    print(
        "Korean syllable / Korean jamo embedding parameters: "
        f"{syllable_count / jamo_count:,.1f} times"
    )


if __name__ == "__main__":
    main()
