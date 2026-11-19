import torch
from torch import nn

from common.seed import set_seed


def main() -> None:
    set_seed(0)
    x = torch.randn(4, 8, dtype=torch.float64) * 3 + 5
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    manual = (x - mean) / torch.sqrt(var + 1e-5)

    ln = nn.LayerNorm(8, dtype=torch.float64)
    y = ln(x)
    torch.testing.assert_close(manual, y)
    print("assert_close passed: manual matches nn.LayerNorm")
    print("row mean: " + " ".join(f"{v:.4f}" for v in y.mean(dim=-1)))
    print(
        "row variance: "
        + " ".join(f"{v:.4f}" for v in y.var(dim=-1, unbiased=False))
    )

    ln.train()
    a = ln(x)
    ln.eval()
    b = ln(x)
    print(f"{torch.equal(a, b)=}")
    print(f"{list(ln.state_dict().keys())=}")
    print(f"{ln(x[:1]).shape=}")

    bn = nn.BatchNorm1d(8, dtype=torch.float64)
    bn.train()
    try:
        bn(x[:1])
    except ValueError as error:
        print(f"{type(error).__name__}: {str(error).splitlines()[0]}")


if __name__ == "__main__":
    main()
