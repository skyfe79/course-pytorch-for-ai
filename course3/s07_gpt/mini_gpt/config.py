from dataclasses import dataclass

from s03_tokenizers.workbench.build import VOCAB_DIR
from s03_tokenizers.workbench.char_tokenizer import CharTokenizer


@dataclass
class ModelConfig:
    vocab_size: int
    block_size: int = 256
    d_model: int = 192
    n_heads: int = 6
    n_layers: int = 6
    dropout: float = 0.1

    def __post_init__(self):
        if self.d_model % self.n_heads != 0:
            raise ValueError(
                f"d_model {self.d_model} is not divisible by "
                f"n_heads {self.n_heads}"
            )

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


@dataclass
class TrainConfig:
    batch_size: int = 32
    lr: float = 3e-4
    warmup_steps: int = 300
    max_steps: int = 6000
    eval_interval: int = 300


def load_tokenizer():
    return CharTokenizer.load(VOCAB_DIR / "en_char.json")


def make_config():
    return ModelConfig(vocab_size=len(load_tokenizer()))


def main():
    config = make_config()
    print(config)
    print(TrainConfig())
    print(f"head_dim: {config.head_dim}")
    print(f"vocab_size: {config.vocab_size}")
    assert config.vocab_size == 69
    assert config.head_dim == 32


if __name__ == "__main__":
    main()
