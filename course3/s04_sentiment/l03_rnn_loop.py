import torch
from torch import nn

from common.seed import set_seed


class RNNCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.W_x = nn.Parameter(torch.randn(input_size, hidden_size) * 0.1)
        self.W_h = nn.Parameter(torch.randn(hidden_size, hidden_size) * 0.1)
        self.b = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, x, h):
        return torch.tanh(x @ self.W_x + h @ self.W_h + self.b)


def run_loop(cell, x, h):
    outputs = []
    for t in range(x.shape[1]):
        h = cell(x[:, t], h)
        outputs.append(h)
    return torch.stack(outputs, dim=1), h


@torch.no_grad()
def copy_from_rnn(cell, rnn):
    cell.W_x.copy_(rnn.weight_ih_l0.T)
    cell.W_h.copy_(rnn.weight_hh_l0.T)
    cell.b.copy_(rnn.bias_ih_l0 + rnn.bias_hh_l0)


@torch.no_grad()
def compare_with_nn_rnn():
    set_seed(0)
    N, L, E, H = 2, 5, 4, 3
    rnn = nn.RNN(E, H, batch_first=True)
    cell = RNNCell(E, H)
    copy_from_rnn(cell, rnn)
    x = torch.randn(N, L, E)
    h0 = torch.zeros(N, H)
    out, h_last = run_loop(cell, x, h0)
    ref_out, ref_h = rnn(x, h0.unsqueeze(0))

    for name, parameter in rnn.named_parameters():
        print(f"nn.RNN {name}: {tuple(parameter.shape)}")
    for name, parameter in cell.named_parameters():
        print(f"RNNCell {name}: {tuple(parameter.shape)}")
    row = ", ".join(f"{value:.4f}" for value in h_last[0])
    ref_row = ", ".join(f"{value:.4f}" for value in ref_h[0, 0])
    print(f"RNNCell h_last[0]: [{row}]")
    print(f"nn.RNN h_last[0]: [{ref_row}]")
    torch.testing.assert_close(out, ref_out, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(h_last, ref_h[0], rtol=1e-5, atol=1e-6)
    print("Both assert_close checks passed")


@torch.no_grad()
def show_shapes():
    set_seed(0)
    N, L, E, H = 4, 6, 8, 5
    cell = RNNCell(E, H)
    x = torch.randn(N, L, E)
    h = torch.zeros(N, H)
    print(f"x: {tuple(x.shape)}")
    outputs = []
    for t in range(L):
        x_t = x[:, t]
        h = cell(x_t, h)
        outputs.append(h)
        print(f"t={t} x_t: {tuple(x_t.shape)} h: {tuple(h.shape)}")
    out = torch.stack(outputs, dim=1)
    print(f"out: {tuple(out.shape)}")
    print(f"h: {tuple(h.shape)}")
    print(f"Last slice equals h: {torch.equal(out[:, -1], h)}")


def main():
    compare_with_nn_rnn()
    print()
    show_shapes()


if __name__ == "__main__":
    main()
