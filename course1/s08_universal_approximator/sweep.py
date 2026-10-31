from pathlib import Path

from common.device import get_device
from common.seed import set_seed
from s08_universal_approximator.model import ACTIVATIONS, MLP
from s08_universal_approximator.target import DATA_SEED, DATA_SIZE, make_data
from s08_universal_approximator.train import train


WIDTHS = (4, 8, 16, 32, 64)
DEPTHS = (1, 2, 3)
STEPS = 1800
LR = 0.01
LOSS_THRESHOLD = 0.005
SNAPSHOT_STEPS = (0, 100, 500, STEPS // 2, STEPS)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def run_one(width, depth, activation, x, y, device):
    set_seed(DATA_SEED)
    model = MLP(width, depth, activation).to(device)
    snapshots, final_loss = train(
        model,
        x,
        y,
        steps=STEPS,
        snapshot_steps=SNAPSHOT_STEPS,
        lr=LR,
        verbose=False,
    )
    return model, final_loss, snapshots


def sweep(widths, depths, x, y, device):
    results = []
    print(f"{'width':>5}  {'depth':>5}  {'params':>6}  {'loss':>10}")
    for width in widths:
        for depth in depths:
            model, final_loss, _ = run_one(width, depth, "tanh", x, y, device)
            params = count_parameters(model)
            print(f"{width:5d}  {depth:5d}  {params:6d}  {final_loss:10.6f}")
            results.append(
                {
                    "width": width,
                    "depth": depth,
                    "params": params,
                    "loss": final_loss,
                }
            )
    return results


def pick_smallest(results, threshold):
    qualifying = [result for result in results if result["loss"] < threshold]
    return min(
        qualifying,
        key=lambda result: (result["params"], result["loss"]),
        default=None,
    )


def compare_activations(width, depth, x, y, device):
    results = []
    target = y.detach().cpu()
    step_headers = "  ".join(
        f"{'step ' + str(step):>10}" for step in SNAPSHOT_STEPS
    )
    print(f"activation comparison: width={width} depth={depth}")
    print(f"{'activation':>10}  {step_headers}  {'final loss':>10}")
    for activation in ACTIVATIONS:
        _, final_loss, snapshots = run_one(
            width, depth, activation, x, y, device
        )
        snapshot_losses = {
            step: ((prediction - target) ** 2).mean().item()
            for step, prediction in snapshots.items()
        }
        curve = "  ".join(
            f"{snapshot_losses[step]:10.6f}" for step in SNAPSHOT_STEPS
        )
        print(f"{activation:>10}  {curve}  {final_loss:10.6f}")
        results.append(
            {
                "activation": activation,
                "loss": final_loss,
                "snapshot_losses": snapshot_losses,
            }
        )
    return results


def main():
    device = get_device()
    Path("outputs").mkdir(exist_ok=True)
    x, y = make_data(DATA_SIZE, DATA_SEED)
    x = x.to(device)
    y = y.to(device)
    results = sweep(WIDTHS, DEPTHS, x, y, device)
    smallest = pick_smallest(results, LOSS_THRESHOLD)
    if smallest is None:
        print(f"no configuration under {LOSS_THRESHOLD:g}")
        return
    print(
        f"smallest under {LOSS_THRESHOLD:g}: "
        f"width={smallest['width']} depth={smallest['depth']} "
        f"params={smallest['params']} loss={smallest['loss']:.6f}"
    )
    activation_results = compare_activations(
        smallest["width"], smallest["depth"], x, y, device
    )
    best = min(activation_results, key=lambda result: result["loss"])
    print(f"best activation: {best['activation']} loss={best['loss']:.6f}")


if __name__ == "__main__":
    main()
