import torch
from torch import nn

from common.seed import set_seed


def show_batch_statistics() -> nn.BatchNorm1d:
    set_seed(0)
    x = torch.randn(64, 8, dtype=torch.float64) * 3 + 5
    bn = nn.BatchNorm1d(8, dtype=torch.float64)
    bn.train()
    batch_mean = x.mean(dim=0)
    batch_var = x.var(dim=0, unbiased=False)
    x_hat = (x - batch_mean) / torch.sqrt(batch_var + bn.eps)
    old_mean = bn.running_mean.clone()
    old_var = bn.running_var.clone()
    out = bn(x)

    print("Batch statistics")
    print(f"input mean {x.mean().item():.4f}  std {x.std().item():.4f}")
    print(f"train matches manual: {torch.allclose(out, x_hat)}")
    expected_mean = 0.9 * old_mean + 0.1 * batch_mean
    unbiased_var = x.var(dim=0, unbiased=True)
    expected_var = 0.9 * old_var + 0.1 * unbiased_var
    print(
        f"running mean update: {torch.allclose(bn.running_mean, expected_mean)}"
    )
    print(
        f"running var update: {torch.allclose(bn.running_var, expected_var)}"
    )
    print("running mean: " + " ".join(f"{v:.4f}" for v in bn.running_mean))
    print("running var: " + " ".join(f"{v:.4f}" for v in bn.running_var))
    print("batch mean: " + " ".join(f"{v:.4f}" for v in batch_mean))

    print("\nRunning mean convergence")
    for passes in range(2, 51):
        bn(x)
        if passes in (2, 5, 10, 20, 50):
            error = (bn.running_mean - batch_mean).abs().mean().item()
            print(
                f"passes {passes:2d}  "
                + " ".join(f"{v:.4f}" for v in bn.running_mean)
                + f"  mean absolute error {error:.4f}"
            )
    return bn


def main() -> None:
    show_batch_statistics()


if __name__ == "__main__":
    main()
