import matplotlib.pyplot as plt
import torch

from common.plotting import save_figure
from common.seed import set_seed


def grad_norms(W_x, W_h, b, x):
    h = torch.zeros(1, W_h.shape[0])
    hs = []
    for t in range(x.shape[0]):
        h = torch.tanh(x[t] @ W_x + h @ W_h + b)
        h.retain_grad()
        hs.append(h)
    hs[-1].sum().backward()
    return [state.grad.norm().item() for state in hs]


def measured_factor(norms):
    steps = len(norms) - 1
    return (norms[0] / norms[-1]) ** (1 / steps)


def main():
    set_seed(0)
    H = 8
    base_W = torch.randn(H, H)
    rho = torch.linalg.eigvals(base_W).abs().max()
    v0 = torch.randn(H)
    targets = (0.9, 1.0, 1.1)
    fig, ax = plt.subplots()
    for target_rho in targets:
        W = base_W / rho * target_rho
        actual_rho = torch.linalg.eigvals(W).abs().max().item()
        v = v0.clone()
        norms = []
        for _ in range(50):
            v = W @ v
            norms.append(v.norm().item())
        factor = (norms[49] / norms[24]) ** (1 / 25)
        print(
            f"Matrix target rho={target_rho:.1f}: rho(W)={actual_rho:.6f} "
            f"norm k=50={norms[-1]:.6e} growth factor={factor:.6f}"
        )
        ax.semilogy(range(1, 51), norms, label=f"rho = {target_rho:.1f}")
    ax.set_xlabel("k")
    ax.set_ylabel(r"$\|W^k v\|_2$")
    ax.set_title("Repeated matrix multiplication")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    path = save_figure(fig, "outputs/s04_sentiment/l05_matrix_power.png")
    print(f"Saved: {path}")

    set_seed(0)
    T, E, H = 20, 4, 8
    W_x = (torch.randn(E, H) * 0.1).requires_grad_()
    W_h = torch.randn(H, H) * 0.2
    b = torch.zeros(H)
    x = torch.randn(T, 1, E)
    rho_h = torch.linalg.eigvals(W_h).abs().max()
    variants = [("original", W_h)]
    variants.extend(
        (f"target {target:.1f}", W_h / rho_h * target)
        for target in targets
    )
    for label, recurrent_W in variants:
        norms = grad_norms(W_x, recurrent_W, b, x)
        actual_rho = torch.linalg.eigvals(recurrent_W).abs().max().item()
        factor = measured_factor(norms)
        print(
            f"RNN {label}: rho(W_h)={actual_rho:.6f} "
            f"measured factor per step={factor:.6f} "
            f"first={norms[0]:.6e} last={norms[-1]:.6e}"
        )


if __name__ == "__main__":
    main()
