import torch
import torch.nn.functional as F


def softmax_jacobian(p):
    return torch.diag(p) - torch.outer(p, p)


def main():
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    scores = torch.tensor([2.0, 1.0, 0.0])
    p = F.softmax(scores, dim=0)
    p_shifted = F.softmax(scores + 100, dim=0)
    print(f"p: {p}")
    print(f"p_shifted: {p_shifted}")
    print(f"shift keeps weights: {torch.allclose(p, p_shifted)}")

    for c in [1, 2, 5, 10]:
        p = F.softmax(scores * c, dim=0)
        J = softmax_jacobian(p)
        weights = ", ".join(f"{weight.item():.4f}" for weight in p)
        print(
            f"c={c}  p=[{weights}]  max={p.max().item():.5f}"
            f"  ||J||_F={torch.linalg.matrix_norm(J).item():.4f}"
        )

    J = softmax_jacobian(F.softmax(scores, dim=0))
    print(f"J at c=1:\n{J}")
    J = softmax_jacobian(F.softmax(scores * 10, dim=0))
    print(f"J at c=10:\n{J}")

    autograd_J = torch.autograd.functional.jacobian(
        lambda z: F.softmax(z, dim=0), scores
    )
    J = softmax_jacobian(F.softmax(scores, dim=0))
    print(f"matches autograd: {torch.allclose(autograd_J, J)}")


if __name__ == "__main__":
    main()
