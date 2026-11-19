import argparse
import csv
from dataclasses import replace
from pathlib import Path

from s07_cifar10.cifar_classifier import data, train
from s07_cifar10.cifar_classifier.config import Config, full_config

CIFAR10_TRAIN_SIZE = 50000
RESULTS_PATH = Path("outputs/s07_cifar10/cifar_classifier/ablation_results.csv")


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


def summarize(run_name: str) -> dict:
    with (train.run_dir_for(run_name) / "log.csv").open(
        newline="", encoding="utf-8",
    ) as file:
        rows = list(csv.DictReader(file))
    best = max(rows, key=lambda row: float(row["val_acc"]))
    return {
        "run": run_name,
        "best_val_acc": float(best["val_acc"]),
        "best_epoch": int(best["epoch"]),
        "final_train_loss": float(rows[-1]["train_loss"]),
        "epochs_run": len(rows),
    }


def make_table(run_names: list[str], reference: str = "full") -> list[dict]:
    rows = [summarize(name) for name in run_names]
    reference_acc = next(
        row["best_val_acc"] for row in rows if row["run"] == reference
    )
    for row in rows:
        row["diff_vs_full"] = round(row["best_val_acc"] - reference_acc, 4)
    return sorted(rows, key=lambda row: row["best_val_acc"], reverse=True)


def print_table(rows: list[dict]) -> None:
    width = max([len("run")] + [len(row["run"]) for row in rows])
    print(
        f"{'run':<{width}} {'best val_acc':>12} {'best epoch':>10} "
        f"{'epochs run':>10} {'final train_loss':>16} {'diff vs full':>12}"
    )
    for row in rows:
        print(
            f"{row['run']:<{width}} {row['best_val_acc']:>12.4f} "
            f"{row['best_epoch']:>10} {row['epochs_run']:>10} "
            f"{row['final_train_loss']:>16.4f} {row['diff_vs_full']:>+12.4f}"
        )


def save_table(rows: list[dict], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "run", "best_val_acc", "best_epoch", "epochs_run",
            "final_train_loss", "diff_vs_full",
        ])
        writer.writeheader()
        writer.writerows(rows)
    return path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--subset", type=int, default=Config().subset)
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--summary-only", action="store_true")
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
    run_names = [name for name, _, _ in runs]
    if "full" not in run_names:
        parser.error("Selected runs must include 'full' as the reference")
    if not args.summary_only:
        run_all(runs)
    rows = make_table(run_names)
    print_table(rows)
    path = save_table(rows, RESULTS_PATH)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
