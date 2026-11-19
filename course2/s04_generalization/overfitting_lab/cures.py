import contextlib
import io
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from common.seed import set_seed
from common.train_loop import fit
from s04_generalization.overfitting_lab.data import (
    fresh_samples,
    make_test,
    make_train,
)
from s04_generalization.overfitting_lab.model import (
    PolyMLP,
    regression_step_fn,
)

SEED = 0
EPOCHS = 1000
LR = 0.01
N_MORE = 200
WEIGHT_DECAY = 1.0
DROPOUT = 0.5
PATIENCE = 50
N_VAL = 20
VAL_SEED = 3
OUT_DIR = Path("outputs") / "overfitting_lab"
INIT_PATH = OUT_DIR / "init_state.pt"
CURES = ["more_data", "weight_decay", "dropout", "early_stop"]


def initial_state():
    if INIT_PATH.exists():
        return torch.load(INIT_PATH, map_location="cpu", weights_only=True)
    set_seed(SEED)
    model = PolyMLP()
    state = model.state_dict()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(state, INIT_PATH)
    return state


def run(cure=None):
    if cure not in (None, "copies", *CURES):
        raise ValueError(f"Unknown cure: {cure}")

    set_seed(SEED)
    dropout = DROPOUT if cure == "dropout" else 0.0
    model = PolyMLP(dropout=dropout)
    model.load_state_dict(initial_state())
    x, y = make_train()
    x_test, y_test = make_test()
    x_val, y_val = x_test, y_test
    patience = None

    if cure == "more_data":
        x_more, y_more = fresh_samples(N_MORE - len(x), seed=2)
        x = torch.cat([x, x_more])
        y = torch.cat([y, y_more])
    elif cure == "copies":
        repeats = N_MORE // len(x)
        x = x.repeat(repeats, 1)
        y = y.repeat(repeats, 1)
    elif cure == "early_stop":
        x_val, y_val = fresh_samples(N_VAL, seed=VAL_SEED)
        patience = PATIENCE

    train_loader = DataLoader(TensorDataset(x, y), batch_size=len(x))
    val_loader = DataLoader(
        TensorDataset(x_val, y_val), batch_size=len(x_val)
    )
    if cure == "weight_decay":
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
        )
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    with contextlib.redirect_stderr(io.StringIO()):
        history = fit(
            model,
            train_loader,
            val_loader,
            optimizer,
            regression_step_fn,
            epochs=EPOCHS,
            device="cpu",
            patience=patience,
        )

    model.eval()
    with torch.inference_mode():
        test_err = F.mse_loss(model(x_test), y_test).item()
    return model, {
        "cure": cure or "baseline",
        "test_err": test_err,
        "epochs_run": len(history),
    }


def main():
    results = {}
    for cure in [None, "copies", *CURES]:
        _, result = run(cure)
        name = result["cure"]
        results[name] = {
            "test_err": result["test_err"],
            "epochs_run": result["epochs_run"],
        }
        print(
            f"{name:<12} test MSE {result['test_err']:.4f}  "
            f"(epochs {result['epochs_run']})"
        )

    baseline = json.loads(
        (OUT_DIR / "baseline.json").read_text(encoding="utf-8")
    )
    matches = abs(results["baseline"]["test_err"] - baseline["test_err"]) < 1e-6
    print(f"matches baseline.json: {matches}")

    print("\ntest MSE")
    for name in ["baseline", *CURES]:
        print(f"{name:<12} {results[name]['test_err']:.4f}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    result_path = OUT_DIR / "cures.json"
    result_path.write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    print(result_path)


if __name__ == "__main__":
    main()
