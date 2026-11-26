from s03_tokenizers.l03_char_tokenizer import (
    decode,
    load_nsmc_reviews,
    load_shakespeare_text,
)


SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]


def build_vocab(train_text):
    chars = sorted(set(train_text))
    itos = SPECIALS + chars
    stoi = {token: i for i, token in enumerate(itos)}
    return stoi, itos


def encode(text, stoi):
    unk_id = stoi["<UNK>"]
    return [stoi.get(ch, unk_id) for ch in text]


def check_reserved(stoi):
    assert stoi["<PAD>"] == 0
    assert stoi["<UNK>"] == 1
    assert stoi["<BOS>"] == 2
    assert stoi["<EOS>"] == 3


def show_round_trip(text, stoi, itos):
    ids = encode(text, stoi)
    back = decode(ids, itos)
    print(f"\nNSMC text: {text}")
    print(f"Encoded: {ids}")
    print(f"Decoded: {back}")
    print(f"Round trip matches: {back == text}")


def count_unknowns(text, stoi):
    ids = encode(text, stoi)
    unk_count = ids.count(stoi["<UNK>"])
    unseen_chars = set(text) - stoi.keys()
    return unk_count, len(unseen_chars)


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
        check_reserved(stoi)
        print(f"\n{name} train vocabulary")
        for token in SPECIALS:
            print(f"{token} -> {stoi[token]}")
        observed_count = len(itos) - len(SPECIALS)
        print(f"Observed characters: {observed_count:,}")
        print(f"Vocabulary size: {len(itos):,} = {observed_count:,} + 4")
        print("First ordinary characters:")
        for ch in itos[4:14]:
            print(f"{repr(ch)} -> {stoi[ch]}")

    assert "😀" not in nsmc_stoi
    show_round_trip("이 영화 정말 최고 😀", nsmc_stoi, nsmc_itos)
    show_round_trip("정말 재밌다", nsmc_stoi, nsmc_itos)

    validation_texts = [
        load_shakespeare_text("val"),
        "".join(load_nsmc_reviews("val")),
    ]
    for (name, stoi, _), text in zip(corpora, validation_texts):
        unk_count, unseen_count = count_unknowns(text, stoi)
        print(f"\n{name} validation UNK positions: {unk_count:,}")
        print(f"Distinct unseen characters: {unseen_count:,}")


if __name__ == "__main__":
    main()
