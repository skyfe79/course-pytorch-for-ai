import contextlib
import io
import json
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common.plotting import save_figure
from common.run_log import save_config
from common.seed import set_seed
from common.train_loop import fit
from s04_generalization.overfitting_lab.data import (
    NOISE,
    N_TEST,
    N_TRAIN,
    make_test,
    make_train,
    true_fn,
)
from s04_generalization.overfitting_lab.model import (
    DEGREE,
    HIDDEN,
    PolyMLP,
    regression_step_fn,
)

config = {
    "seed": 0,
    "epochs": 1000,
    "lr": 0.01,
    "optimizer": "Adam",
    "degree": DEGREE,
    "hidden": HIDDEN,
    "noise": NOISE,
    "n_train": N_TRAIN,
    "n_test": N_TEST,
    "device": "cpu",
}
RUN_DIR = Path("runs") / "overfitting_baseline"
OUT_DIR = Path("outputs") / "overfitting_lab"
RESULT_PATH = OUT_DIR / "baseline.json"


def mse(model, x, y):
    model.eval()
    with torch.inference_mode():
        return F.mse_loss(model(x), y).item()


def train_baseline():
    set_seed(config["seed"])
    x, y = make_train()
    x_test, y_test = make_test()
    train_loader = DataLoader(TensorDataset(x, y), batch_size=len(x))
    val_loader = DataLoader(
        TensorDataset(x_test, y_test), batch_size=len(x_test)
    )
    model = PolyMLP()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    if RUN_DIR.exists():
        shutil.rmtree(RUN_DIR)
    save_config(RUN_DIR, config)
    with contextlib.redirect_stderr(io.StringIO()):
        history = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            regression_step_fn,
            epochs=config["epochs"],
            device="cpu",
            run_dir=RUN_DIR,
        )
    return model, history, (x, y), (x_test, y_test)


def main():
    model, history, (x, y), (x_test, y_test) = train_baseline()
    for row in history:
        if row["epoch"] % 100 == 0:
            print(
                f"epoch {row['epoch']:4d}: "
                f"train_loss={row['train_loss']:.4f}, "
                f"test_loss={row['val_loss']:.4f}"
            )

    train_err = mse(model, x, y)
    test_err = mse(model, x_test, y_test)
    print(f"train MSE: {train_err:.2e}")
    print(f"test MSE: {test_err:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_PATH.write_text(
        json.dumps(
            {
                "config": config,
                "train_err": train_err,
                "test_err": test_err,
                "epochs_run": len(history),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(RESULT_PATH)

    grid = torch.linspace(-1, 1, 1000).unsqueeze(1)
    model.eval()
    with torch.inference_mode():
        fitted = model(grid)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].plot(
        grid[:, 0], true_fn(grid)[:, 0], color="tab:blue",
        label="true function",
    )
    axes[0].plot(
        grid[:, 0], fitted[:, 0], color="tab:orange", label="fitted curve"
    )
    axes[0].scatter(
        x_test[:, 0], y_test[:, 0], s=10, alpha=0.15, color="tab:gray",
        label="test points",
    )
    axes[0].scatter(
        x[:, 0], y[:, 0], s=30, color="black", label="train points",
        zorder=3,
    )
    axes[0].set_xlabel("x")
    axes[0].set_ylabel("y")
    axes[0].set_title("Polynomial MLP fit")
    axes[0].legend()

    epochs = [row["epoch"] for row in history]
    axes[1].plot(
        epochs, [row["train_loss"] for row in history], label="train_loss"
    )
    axes[1].plot(
        epochs, [row["val_loss"] for row in history], label="test_loss"
    )
    axes[1].set_yscale("log")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("MSE")
    axes[1].set_title("Training and test loss")
    axes[1].legend()
    fig.tight_layout()
    output_path = save_figure(fig, OUT_DIR / "baseline_fit.png")
    print(output_path)


if __name__ == "__main__":
    main()
