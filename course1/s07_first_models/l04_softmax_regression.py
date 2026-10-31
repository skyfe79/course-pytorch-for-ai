import torch
import torch.nn.functional as F


def softmax(z):
    e = z.exp()
    return e / e.sum(dim=-1, keepdim=True)


def cross_entropy(logits, y):
    p = softmax(logits)
    n = logits.shape[0]
    picked = p[torch.arange(n), y]
    return -(picked.log()).mean()


def check_cross_entropy():
    logits = torch.tensor([[2.0, 1.0, 0.1]])
    y = torch.tensor([0])
    p = softmax(logits)
    loss = cross_entropy(logits, y)
    print(f"softmax: {p}")
    print(f"probability sum: {p.sum(dim=-1)}")
    print(f"cross_entropy: {loss.item():.6f}")
    torch.testing.assert_close(p, torch.softmax(logits, dim=-1))
    print("softmax assert_close passed")
    torch.testing.assert_close(loss, F.cross_entropy(logits, y))
    print("cross_entropy assert_close passed")


def show_naive_overflow():
    z = torch.tensor([[1000.0, 1001.0, 1002.0]])
    y = torch.tensor([0])
    print(f"exp(big logits): {z.exp()}")
    print(f"naive softmax: {softmax(z)}")
    print(f"naive cross_entropy: {cross_entropy(z, y).item():.6f}")


def main():
    check_cross_entropy()
    print()
    show_naive_overflow()


if __name__ == "__main__":
    main()
