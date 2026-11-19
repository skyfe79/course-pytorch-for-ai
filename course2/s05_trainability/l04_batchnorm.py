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


def compare_train_eval(bn: nn.BatchNorm1d) -> None:
    bn.train()
    for _ in range(20):
        bn(torch.randn(64, 8, dtype=bn.running_mean.dtype) * 3 + 5)
    x_new = torch.randn(5, 8, dtype=bn.running_mean.dtype) * 3 + 5
    out_train = bn(x_new)
    bn.eval()
    out_eval = bn(x_new)

    print("\nTrain and eval")
    for name, output in (("train", out_train), ("eval", out_eval)):
        print(
            f"{name}  mean {output.mean().item():.4f}"
            f"  std {output.std(unbiased=False).item():.4f}"
        )
    print(f"train matches eval: {torch.allclose(out_train, out_eval)}")
    manual = (x_new - bn.running_mean) / torch.sqrt(bn.running_var + bn.eps)
    print(
        f"eval matches running statistics: {torch.allclose(out_eval, manual)}"
    )
    out_single = bn(x_new[:1])
    print(f"eval batch 1 shape: {out_single.shape}")
    print(
        "eval batch 1 matches full batch: "
        f"{torch.allclose(out_single, out_eval[:1])}"
    )


def show_small_batch_instability() -> None:
    print("\nBatch mean variability")
    for batch_size in (2, 8, 64, 512):
        means = torch.stack(
            [
                (torch.randn(batch_size, 8) * 3 + 5).mean(dim=0)
                for _ in range(200)
            ]
        )
        print(
            f"batch {batch_size:3d}"
            f"  mean std {means.std(dim=0).mean().item():.4f}"
        )

    print("\nTrain batch 1")
    bn = nn.BatchNorm1d(8)
    bn.train()
    try:
        bn(torch.randn(1, 8))
    except ValueError as error:
        print(str(error).splitlines()[0])

    print("\nBatch companions")
    sample = torch.full((1, 8), 5.0)
    batch_low = torch.cat((sample, torch.full((1, 8), 2.0)), dim=0)
    batch_high = torch.cat((sample, torch.full((1, 8), 8.0)), dim=0)
    out_low = bn(batch_low)[0]
    out_high = bn(batch_high)[0]
    print("sample with 2: " + " ".join(f"{v:.4f}" for v in out_low))
    print("sample with 8: " + " ".join(f"{v:.4f}" for v in out_high))
    print(f"same sample matches: {torch.allclose(out_low, out_high)}")


def main() -> None:
    bn = show_batch_statistics()
    compare_train_eval(bn)
    show_small_batch_instability()


if __name__ == "__main__":
    main()
