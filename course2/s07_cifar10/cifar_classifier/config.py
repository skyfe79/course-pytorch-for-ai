from dataclasses import dataclass, replace


@dataclass
class Config:
    seed: int = 0
    batch_size: int = 128
    epochs: int = 3
    lr: float = 0.01
    subset: int | None = 10000
    val_size: int = 5000
    augment: bool = True
    data_dir: str = "data"
    run_name: str = "baseline"

    optimizer: str = "sgd"
    weight_decay: float = 0.0
    warmup_steps: int = 0
    use_schedule: bool = False

    dropout_p: float = 0.0
    patience: int | None = None

    he_init: bool = False
    use_batchnorm: bool = True


def full_config(**overrides) -> Config:
    cfg = Config(
        run_name="full",
        optimizer="adamw",
        lr=1e-3,
        weight_decay=0.05,
        warmup_steps=100,
        use_schedule=True,
        dropout_p=0.3,
        patience=3,
        he_init=True,
        use_batchnorm=True,
    )
    return replace(cfg, **overrides)


def main() -> None:
    baseline = Config()
    full = full_config()
    fields = (
        "augment", "optimizer", "weight_decay", "warmup_steps", "use_schedule",
        "dropout_p", "patience", "he_init", "use_batchnorm", "lr",
    )
    print(f"{'field':<18} {'baseline':>12} {'full':>12}")
    for field in fields:
        print(
            f"{field:<18} {str(getattr(baseline, field)):>12} "
            f"{str(getattr(full, field)):>12}"
        )


if __name__ == "__main__":
    main()
