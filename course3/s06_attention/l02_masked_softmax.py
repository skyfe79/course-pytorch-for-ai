import torch
import torch.nn.functional as F

from common.seed import set_seed


def mask_future(scores):
    T = scores.shape[0]
    tril = torch.tril(torch.ones(T, T))
    masked = scores.masked_fill(tril == 0, float("-inf"))
    return tril, masked


def causal_weights(masked):
    return F.softmax(masked, dim=-1)


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    T = 8
    scores = torch.randn(T, T)
    tril, masked = mask_future(scores)

    print(f"scores shape: {tuple(scores.shape)}")
    print(f"scores:\n{scores}")
    print(f"tril:\n{tril}")
    print(f"masked:\n{masked}")
    upper_is_neginf = torch.isneginf(masked[tril == 0]).all().item()
    print(f"Upper triangle all -inf: {upper_is_neginf}")
    lower_unchanged = torch.equal(masked[tril == 1], scores[tril == 1])
    print(f"Lower triangle unchanged: {lower_unchanged}")

    wei = causal_weights(masked)
    print(f"wei:\n{wei}")
    print(f"wei row sums: {wei.sum(dim=-1)}")
    future_is_zero = (wei.triu(1) == 0).all().item()
    print(f"Future weights all zero: {future_is_zero}")
    print(f"Any NaN in wei: {torch.isnan(wei).any().item()}")

    B, C = 4, 2
    x = torch.randn(B, T, C)
    out = wei @ x
    print(
        f"Matmul shapes: {tuple(wei.shape)} @ {tuple(x.shape)}"
        f" -> {tuple(out.shape)}"
    )
    first_matches = torch.allclose(out[0, 0], x[0, 0])
    print(f"out[0, 0] equals x[0, 0]: {first_matches}")


if __name__ == "__main__":
    main()
