import json
from pathlib import Path

from s03_tokenizers.workbench.normalize import normalize


SPECIALS = ["<PAD>", "<UNK>", "<BOS>", "<EOS>"]


class CharTokenizer:
    def __init__(self, vocab):
        assert vocab[:len(SPECIALS)] == SPECIALS
        self.vocab = vocab
        self.stoi = {token: i for i, token in enumerate(vocab)}
        self.pad_id = self.stoi["<PAD>"]
        self.unk_id = self.stoi["<UNK>"]
        self.bos_id = self.stoi["<BOS>"]
        self.eos_id = self.stoi["<EOS>"]

    @classmethod
    def units(cls, text):
        return normalize(text)

    @classmethod
    def from_text(cls, text):
        return cls(SPECIALS + sorted(set(cls.units(text))))

    def encode(self, text) -> list[int]:
        return [self.stoi.get(unit, self.unk_id) for unit in self.units(text)]

    def decode(self, ids) -> str:
        return "".join(self.vocab[i] for i in ids)

    def save(self, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(self.vocab, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding="utf-8") as f:
            return cls(json.load(f))

    def __len__(self):
        return len(self.vocab)


def main():
    english = CharTokenizer.from_text("to be or not to be")
    print(f"English vocabulary size: {len(english)}")
    print(f"First entries: {list(enumerate(english.vocab[:8]))}")
    text = "to be!"
    ids = english.encode(text)
    print(f"English input: {text}")
    print(f"IDs: {ids}")
    print(f"Decoded: {english.decode(ids)}")

    korean = CharTokenizer.from_text("정말 재밌다 정말 좋다")
    text = "정말 좋다"
    ids = korean.encode(text)
    print(f"Korean vocabulary size: {len(korean)}")
    print(f"Korean input: {text}")
    print(f"IDs: {ids}")
    print(f"Decoded: {korean.decode(ids)}")


if __name__ == "__main__":
    main()
