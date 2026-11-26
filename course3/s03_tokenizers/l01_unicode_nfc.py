import unicodedata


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


if __name__ == "__main__":
    demo_forms()
