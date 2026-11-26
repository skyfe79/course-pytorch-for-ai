import torch
import torch.nn.functional as F
from torch import nn

from common.seed import set_seed


def main():
    set_seed(0)
    torch.set_printoptions(precision=4)
    V = 6
    d = 4
    emb = nn.Embedding(V, d)
    ids = torch.tensor([3, 0, 3])

    print(f"Embedding weight shape (V rows, d columns): {emb.weight.shape}")
    print("Embedding weight table:")
    print(emb.weight.detach())

    out = emb(ids)
    print(f"Input IDs: {ids}")
    print(f"Input shape: {ids.shape}")
    print(f"Output shape (input shape followed by d): {out.shape}")
    print("Lookup output:")
    print(out.detach())
    print(
        "Lookup equals indexed weight rows:",
        torch.equal(out, emb.weight[ids]),
    )
    print(f"Repeated ID returns the same row: {torch.equal(out[0], out[2])}")

    oh = F.one_hot(ids, V).float()
    print(f"One-hot shape: {oh.shape}")
    print("One-hot tensor:")
    print(oh)

    via_matmul = oh @ emb.weight
    torch.testing.assert_close(via_matmul, emb(ids))
    print("assert_close passed: one-hot @ weight == emb(ids)")


if __name__ == "__main__":
    main()
