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


def logsumexp(z):
    m = z.max(dim=-1, keepdim=True).values
    return m + (z - m).exp().sum(dim=-1, keepdim=True).log()


def log_softmax(z):
    return z - torch.logsumexp(z, dim=-1, keepdim=True)


def cross_entropy_stable(logits, y):
    n = logits.shape[0]
    return -log_softmax(logits)[torch.arange(n), y].mean()


def check_stable_cross_entropy():
    z = torch.tensor([[1000.0, 1001.0, 1002.0]])
    y = torch.tensor([0])
    hand = logsumexp(z)
    official = torch.logsumexp(z, dim=-1, keepdim=True)
    print(f"hand logsumexp: {hand}")
    print(f"torch.logsumexp: {official}")
    torch.testing.assert_close(hand, official)
    print("logsumexp assert_close passed")

    log_p = log_softmax(z)
    print(f"log_softmax: {log_p}")
    torch.testing.assert_close(
        log_p, F.log_softmax(z, dim=-1), rtol=1e-5, atol=2e-5
    )
    print("log_softmax assert_close passed")

    loss = cross_entropy_stable(z, y)
    print(f"stable cross_entropy: {loss.item():.6f}")
    torch.testing.assert_close(loss, F.cross_entropy(z, y))
    print("stable cross_entropy assert_close passed")


def main():
    check_cross_entropy()
    print()
    show_naive_overflow()
    print()
    check_stable_cross_entropy()


if __name__ == "__main__":
    main()
