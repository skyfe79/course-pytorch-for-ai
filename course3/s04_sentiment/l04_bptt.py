import torch

from common.seed import set_seed


def main():
    set_seed(0)
    T, E, H = 20, 4, 8
    W_x = (torch.randn(E, H) * 0.1).requires_grad_()
    W_h = (torch.randn(H, H) * 0.2).requires_grad_()
    b = torch.zeros(H, requires_grad=True)
    x = torch.randn(T, 1, E)
    h = torch.zeros(1, H)
    hs = []

    for t in range(T):
        h = torch.tanh(x[t] @ W_x + h @ W_h + b)
        h.retain_grad()
        hs.append(h)

    hs[-1].sum().backward()

    norms = [state.grad.norm().item() for state in hs]
    for t, norm in enumerate(norms):
        steps_back = T - 1 - t
        print(f"t={t:02d} steps back={steps_back:02d} grad norm={norm:.6e}")
    print(
        f"first={norms[0]:.6e} last={norms[-1]:.6e} "
        f"ratio first/last={norms[0] / norms[-1]:.6e}"
    )


if __name__ == "__main__":
    main()
