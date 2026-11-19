import torch

from common.seed import set_seed


def conv2d_loops(x, k):
    H, W = x.shape
    kh, kw = k.shape
    out = torch.zeros(H - kh + 1, W - kw + 1, dtype=x.dtype)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (x[i : i + kh, j : j + kw] * k).sum()
    return out


def main() -> None:
    set_seed(0)
    x = torch.randn(5, 5, dtype=torch.float64)
    k = torch.randn(3, 3, dtype=torch.float64)
    out_loops = conv2d_loops(x, k)
    print(f"Input:\n{x}")
    print(f"Kernel:\n{k}")
    print(f"Loop output:\n{out_loops}")
    print(f"Output shape: {tuple(out_loops.shape)}")


if __name__ == "__main__":
    main()
