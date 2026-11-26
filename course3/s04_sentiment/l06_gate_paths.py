import matplotlib.pyplot as plt
import torch

from common.plotting import save_figure
from common.seed import set_seed


def run_tanh(x, U, W):
    h = torch.zeros(1, W.shape[0])
    states = []
    for t in range(x.shape[0]):
        h = torch.tanh(x[t] @ U + h @ W)
        h.retain_grad()
        states.append(h)
    states[-1].sum().backward()
    return [state.grad.norm().item() for state in states]


def run_gated(x, U, f, i):
    c = torch.zeros(1, U.shape[1])
    states = []
    for t in range(x.shape[0]):
        g = torch.tanh(x[t] @ U)
        c = f * c + i * g
        c.retain_grad()
        states.append(c)
    states[-1].sum().backward()
    return [state.grad.norm().item() for state in states]


def measured_factor(norms):
    steps = len(norms) - 1
    return (norms[0] / norms[-1]) ** (1 / steps)


def main():
    set_seed(0)
    state = torch.tensor([2.0, 2.0])
    gate = torch.tensor([0.9, 0.1])
    result = state * gate
    print(
        f"gate example: (2, 2) * (0.9, 0.1) = "
        f"({result[0]:.1f}, {result[1]:.1f})"
    )

    T, E, H = 50, 4, 8
    U = (torch.randn(E, H) * 0.1).requires_grad_()
    W = torch.randn(H, H) * 0.2
    rho = torch.linalg.eigvals(W).abs().max()
    W = W / rho * 0.9
    x = torch.randn(T, 1, E)
    runs = [("tanh rho=0.9", run_tanh(x, U, W))]
    for keep in (0.99, 0.9):
        f = torch.full((H,), keep)
        i = 1 - f
        norms = run_gated(x, U, f, i)
        runs.append((f"gated f={keep}", norms))

    samples = (0, 10, 20, 30, 40, 49)
    print(f"Gradient norms at steps back {samples}:")
    fig, ax = plt.subplots()
    for label, norms in runs:
        values = ", ".join(f"{norms[-1 - k]:.6e}" for k in samples)
        print(
            f"{label}: [{values}] "
            f"ratio first/last={norms[0] / norms[-1]:.6e} "
            f"measured factor per step={measured_factor(norms):.6f}"
        )
        ax.semilogy(range(T), norms[::-1], label=label)
    print(
        f"49-step references: 0.99**49={0.99**49:.6e} "
        f"0.9**49={0.9**49:.6e}"
    )
    ax.set_xlabel("Steps back from final state")
    ax.set_ylabel("State gradient norm")
    ax.set_title("Overwrite and gated additive gradient paths")
    ax.legend()
    ax.grid(True, which="both", alpha=0.3)
    path = save_figure(fig, "outputs/s04_sentiment/l06_gate_paths.png")
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
