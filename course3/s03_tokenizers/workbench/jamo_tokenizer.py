import unicodedata

from s03_tokenizers.workbench.char_tokenizer import CharTokenizer
from s03_tokenizers.workbench.normalize import normalize


class JamoTokenizer(CharTokenizer):
    @classmethod
    def units(cls, text):
        return unicodedata.normalize("NFD", normalize(text))

    def decode(self, ids) -> str:
        return normalize(super().decode(ids))


def main():
    tokenizer = JamoTokenizer.from_text("정말 재밌다 정말 좋다 ㅋㅋ 크")
    text = "정말 재밌다"
    ids = tokenizer.encode(text)
    decoded = tokenizer.decode(ids)
    print(f"Input: {text}")
    print(f"Syllable characters (including spaces): {len(normalize(text))}")
    print(f"Jamo IDs (including spaces): {len(ids)}")
    print(f"IDs: {ids}")
    print(f"Decoded: {decoded}")
    print(f"Round trip matches: {decoded == text}")

    compatibility = "ㅋ"
    initial = unicodedata.normalize("NFD", "크")[0]
    compatibility_id = tokenizer.stoi[compatibility]
    initial_id = tokenizer.stoi[initial]
    print(
        f"{compatibility!r} (U+{ord(compatibility):04X}) ID: "
        f"{compatibility_id} | {initial!r} (U+{ord(initial):04X}) ID: "
        f"{initial_id}; different IDs: {compatibility_id != initial_id}"
    )


if __name__ == "__main__":
    main()
