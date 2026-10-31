from pathlib import Path

import torch

from common.device import get_device
from s08_universal_approximator.model import MLP
from s08_universal_approximator.sweep import run_one
from s08_universal_approximator.target import DATA_SEED, DATA_SIZE, make_data


BEST_WIDTH = 16
BEST_DEPTH = 3
BEST_ACTIVATION = "gelu"
CHECKPOINT_PATH = Path("outputs/best_mlp.pt")


def save_best(model, path):
    torch.save(model.state_dict(), path)


def load_into(path, width, depth, activation):
    model = MLP(width, depth, activation)
    state = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(state)
    return model


def check_same(a, b, x):
    a.eval()
    b.eval()
    with torch.no_grad():
        pa = a(x)
        pb = b(x)
        torch.testing.assert_close(pa, pb)
        return (pa - pb).abs().max().item()


def main():
    device = get_device()
    Path("outputs").mkdir(exist_ok=True)
    x, y = make_data(DATA_SIZE, DATA_SEED)
    x = x.to(device)
    y = y.to(device)
    model, final_loss, _ = run_one(
        BEST_WIDTH, BEST_DEPTH, BEST_ACTIVATION, x, y, device
    )
    print(f"final MSE: {final_loss:.6f}")
    model = model.cpu()
    save_best(model, CHECKPOINT_PATH)
    print(f"saved: {CHECKPOINT_PATH}")
    for name, value in model.state_dict().items():
        print(f"{name}: {tuple(value.shape)}")
    restored = load_into(
        CHECKPOINT_PATH, BEST_WIDTH, BEST_DEPTH, BEST_ACTIVATION
    )
    max_difference = check_same(model, restored, x.cpu())
    print(f"max abs diff: {max_difference}")
    print("predictions match")


if __name__ == "__main__":
    main()
