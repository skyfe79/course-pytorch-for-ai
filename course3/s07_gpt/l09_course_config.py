from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 69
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


def check_contract():
    config = ModelConfig()
    assert config.head_dim == 32
    print(config)
    print(f"head_dim: {config.head_dim}")

    try:
        ModelConfig(d_model=190, n_heads=6)
    except ValueError as error:
        print(f"ValueError: {error}")
    else:
        raise AssertionError("bad config was accepted")

    print("contract checks passed")


def main():
    check_contract()


if __name__ == "__main__":
    main()
