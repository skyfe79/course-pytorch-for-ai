import torch
import torch.nn.functional as F

from common.seed import set_seed


def conv2d_loops(x, k):
    H, W = x.shape
    kh, kw = k.shape
    out = torch.zeros(H - kh + 1, W - kw + 1, dtype=x.dtype)
    for i in range(out.shape[0]):
        for j in range(out.shape[1]):
            out[i, j] = (x[i : i + kh, j : j + kw] * k).sum()
    return out


def conv_matrix(k, H, W):
    kh, kw = k.shape
    out_h, out_w = H - kh + 1, W - kw + 1
    M = torch.zeros(out_h * out_w, H * W, dtype=k.dtype)
    for i in range(out_h):
        for j in range(out_w):
            for a in range(kh):
                for b in range(kw):
                    M[i * out_w + j, (i + a) * W + (j + b)] = k[a, b]
    return M


def main() -> None:
    set_seed(0)
    x = torch.randn(5, 5, dtype=torch.float64)
    k = torch.randn(3, 3, dtype=torch.float64)
    out_loops = conv2d_loops(x, k)
    print(f"Input:\n{x}")
    print(f"Kernel:\n{k}")
    print(f"Loop output:\n{out_loops}")
    print(f"Output shape: {tuple(out_loops.shape)}")

    H, W = x.shape
    kh, kw = k.shape
    out_h, out_w = H - kh + 1, W - kw + 1
    M = conv_matrix(k, H, W)
    out_mat = (M @ x.flatten()).reshape(out_h, out_w)
    torch.testing.assert_close(out_mat, out_loops)
    print(f"Matrix shape: {tuple(M.shape)}")
    print(f"Nonzero elements: {torch.count_nonzero(M).item()} / {M.numel()}")
    print("Matrix output matches loop output: passed")

    out_f = F.conv2d(x[None, None], k[None, None])[0, 0]
    torch.testing.assert_close(out_f, out_loops)
    torch.testing.assert_close(out_f, out_mat)
    flipped = conv2d_loops(x, torch.flip(k, dims=(0, 1)))
    print(f"Flipped kernel matches F.conv2d: {torch.allclose(flipped, out_f)}")
    print(f"Flipped kernel max abs difference: {(flipped - out_f).abs().max().item():.6f}")
    print("Loop, matrix, and F.conv2d outputs all matched.")


if __name__ == "__main__":
    main()
