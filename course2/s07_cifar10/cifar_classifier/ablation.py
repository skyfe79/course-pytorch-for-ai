import argparse
from dataclasses import replace

from s07_cifar10.cifar_classifier import data, train
from s07_cifar10.cifar_classifier.config import Config, full_config

CIFAR10_TRAIN_SIZE = 50000


def build_runs(full_cfg: Config) -> list[tuple[str, str, Config]]:
    baseline = replace(
        Config(), epochs=full_cfg.epochs, subset=full_cfg.subset,
        seed=full_cfg.seed, val_size=full_cfg.val_size, run_name="baseline",
    )
    return [
        ("baseline", "Config() defaults", baseline),
        ("full", "—", replace(full_cfg, run_name="full")),
        (
            "no_augmentation", "augment=False",
            replace(full_cfg, run_name="no_augmentation", augment=False),
        ),
        (
            "no_weight_decay", "weight_decay=0.0",
            replace(full_cfg, run_name="no_weight_decay", weight_decay=0.0),
        ),
        (
            "no_batchnorm", "use_batchnorm=False",
            replace(full_cfg, run_name="no_batchnorm", use_batchnorm=False),
        ),
        (
            "fixed_lr", "use_schedule=False",
            replace(
                full_cfg, run_name="fixed_lr",
                use_schedule=False, warmup_steps=0,
            ),
        ),
    ]


def print_runs(runs: list[tuple[str, str, Config]]) -> None:
    print(
        f"{'run name':<18} {'changed switch':<20} "
        f"{'seed':>6} {'val_size':>10}"
    )
    for name, changed, cfg in runs:
        print(f"{name:<18} {changed:<20} {cfg.seed:>6} {cfg.val_size:>10}")


def print_shared_split(runs: list[tuple[str, str, Config]]) -> None:
    shared = runs[0][2]
    for _, _, cfg in runs:
        if cfg.seed != shared.seed or cfg.val_size != shared.val_size:
            raise ValueError("All runs must share the same seed and val_size")
    _, val_indices = data.split_indices(
        CIFAR10_TRAIN_SIZE, shared.val_size, shared.seed,
    )
    print(f"First 5 validation indices: {val_indices[:5]}")


def run_all(runs: list[tuple[str, str, Config]]) -> None:
    print_shared_split(runs)
    for name, changed, cfg in runs:
        print(f"=== run {name} ({changed}) ===")
        history = train.train(cfg)
        best_row = max(history, key=lambda row: row["val_acc"])
        print(
            f"{name}: best val_acc {best_row['val_acc']:.4f} "
            f"at epoch {best_row['epoch']}"
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--subset", type=int, default=Config().subset)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--only", nargs="+", metavar="NAME")
    args = parser.parse_args()
    if args.epochs <= 0:
        parser.error("--epochs must be positive")
    if args.subset is not None and args.subset < 0:
        parser.error("--subset must be non-negative; use 0 for the full split")
    full_cfg = full_config(epochs=args.epochs, subset=args.subset or None)
    runs = build_runs(full_cfg)
    if args.only is not None:
        names = {name for name, _, _ in runs}
        unknown = set(args.only) - names
        if unknown:
            parser.error(f"Unknown run names: {', '.join(sorted(unknown))}")
        runs = [run for run in runs if run[0] in args.only]
    print_runs(runs)
    if args.list:
        print_shared_split(runs)
        return
    run_all(runs)


if __name__ == "__main__":
    main()
