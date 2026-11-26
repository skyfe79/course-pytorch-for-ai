import torch

from common.seed import set_seed


def loop_average(x):
    B, T, C = x.shape
    xbow = torch.zeros(B, T, C)
    for b in range(B):
        for t in range(T):
            xbow[b, t] = x[b, :t + 1].mean(dim=0)
    return xbow


def matmul_average(x):
    T = x.shape[1]
    tril = torch.tril(torch.ones(T, T))
    wei = tril / tril.sum(dim=1, keepdim=True)
    xbow2 = wei @ x
    return tril, wei, xbow2


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    B, T, C = 4, 8, 2
    x = torch.randn(B, T, C)
    xbow = loop_average(x)

    print(f"x shape: {tuple(x.shape)}")
    print(f"x[0]:\n{x[0]}")
    print(f"xbow[0]:\n{xbow[0]}")
    first_matches = torch.equal(xbow[0, 0], x[0, 0])
    print(f"xbow[0, 0] equals x[0, 0]: {first_matches}")
    first_two_mean = (x[0, 0] + x[0, 1]) / 2
    second_matches = torch.allclose(xbow[0, 1], first_two_mean)
    print(f"xbow[0, 1] equals mean of first two rows: {second_matches}")

    tril, wei, xbow2 = matmul_average(x)
    print(f"tril:\n{tril}")
    print(f"wei:\n{wei}")
    print(
        f"Matmul shapes: {tuple(wei.shape)} @ {tuple(x.shape)}"
        f" -> {tuple(xbow2.shape)}"
    )
    print(f"wei row sums: {wei.sum(dim=1)}")
    print(f"torch.allclose(xbow, xbow2): {torch.allclose(xbow, xbow2)}")


if __name__ == "__main__":
    main()
