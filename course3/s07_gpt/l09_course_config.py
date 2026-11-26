from dataclasses import dataclass

from common.device import get_device
from common.seed import set_seed
from s07_gpt.l08_cost_formulas import (
    TinyGPT,
    count_params,
    formula_params,
    measure_step_time,
)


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


def show_budget(config, batch_size):
    model = TinyGPT(
        config.vocab_size,
        config.d_model,
        config.n_heads,
        config.n_layers,
        config.block_size,
    ).cpu()
    formula = formula_params(
        config.n_layers,
        config.d_model,
        config.vocab_size,
        config.block_size,
    )
    n_params = count_params(model)
    attention_mb = (
        batch_size * config.n_heads * config.block_size ** 2 * 4 / 1e6
    )
    print(f"Formula params: {formula:,}")
    print(f"Numel total: {n_params:,}")
    print(
        "Parameter state (16 bytes per parameter): "
        f"{n_params * 16 / 1e6:.1f} MB"
    )
    print(
        "Attention weights per layer (float32): "
        f"{attention_mb:.1f} MB"
    )
    return n_params


def plan_steps(config, batch_size, budget_minutes=10, n_evals=20):
    device = get_device()
    model = TinyGPT(
        config.vocab_size,
        config.d_model,
        config.n_heads,
        config.n_layers,
        config.block_size,
    ).to(device)
    seconds_per_step = measure_step_time(
        model, device, batch_size, config.block_size, config.vocab_size
    )
    max_steps = int(budget_minutes * 60 / seconds_per_step) // 500 * 500
    eval_interval = max_steps // n_evals
    print(f"Seconds per step: {seconds_per_step:.3f}")
    print(f"Time budget: {budget_minutes} min")
    print(f"max_steps: {max_steps:,}")
    print(f"eval_interval: {eval_interval:,}")
    return max_steps, eval_interval


def main():
    set_seed(1337)
    check_contract()
    config = ModelConfig()
    batch_size = 32
    print()
    show_budget(config, batch_size)
    print()
    plan_steps(config, batch_size)


if __name__ == "__main__":
    main()
