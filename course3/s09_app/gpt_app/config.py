from dataclasses import asdict
from functools import cache

from s03_tokenizers.workbench.build import load_tokenizers
from s07_gpt.mini_gpt.config import ModelConfig, TrainConfig


@cache
def vocab_sizes():
    return {name: len(tok) for name, tok in load_tokenizers().items()}


def syllable_config():
    return ModelConfig(vocab_size=vocab_sizes()["ko_syllable"])


def jamo_config():
    return ModelConfig(vocab_size=vocab_sizes()["ko_jamo"])


def main():
    syllable = syllable_config()
    jamo = jamo_config()
    print(f"syllable: {syllable}")
    print(f"jamo: {jamo}")
    first, second = asdict(syllable), asdict(jamo)
    differs = [key for key in first if first[key] != second[key]]
    print(f"differs: {differs}")


if __name__ == "__main__":
    main()
