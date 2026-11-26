import torch
from torch.nn.utils.rnn import pad_sequence

from common.seed import set_seed
from s03_tokenizers.l03_char_tokenizer import load_nsmc_reviews
from s03_tokenizers.l04_special_tokens import SPECIALS, build_vocab, encode


def build_nsmc_vocab():
    train_text = "".join(load_nsmc_reviews("train"))
    stoi, itos = build_vocab(train_text)
    print(f"Specials: {SPECIALS}")
    print(f"Vocabulary size: {len(itos)}")
    return stoi, itos


def pad_demo(stoi):
    PAD_ID = stoi["<PAD>"]
    reviews = ["재밌다", "정말 좋다", "별로"]
    seqs = []
    print("\nPart A: pad_sequence")
    for review in reviews:
        ids = torch.tensor(encode(review, stoi), dtype=torch.long)
        seqs.append(ids)
        print(f"Review: {review!r}, length: {len(ids)}")
        print("IDs:")
        print(ids)
    batch = pad_sequence(seqs, batch_first=True, padding_value=PAD_ID)
    print(f"PAD_ID: {PAD_ID}")
    print(f"Batch shape: {batch.shape}")
    print("Batch:")
    print(batch)
    return batch, PAD_ID


def main():
    set_seed(0)
    torch.set_printoptions(precision=4)
    stoi, itos = build_nsmc_vocab()
    batch, pad_id = pad_demo(stoi)


if __name__ == "__main__":
    main()
