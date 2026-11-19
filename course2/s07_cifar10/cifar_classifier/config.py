from dataclasses import dataclass


@dataclass
class Config:
    seed: int = 0
    batch_size: int = 128
    epochs: int = 3
    lr: float = 0.01
    subset: int | None = 10000
    val_size: int = 5000
    data_dir: str = "data"
    run_name: str = "baseline"
