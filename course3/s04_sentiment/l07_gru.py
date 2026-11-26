import torch
from torch import nn

from common.seed import set_seed


@torch.no_grad()
def gru_one_step():
    set_seed(0)
    input_size, hidden_size = 3, 4
    gru = nn.GRU(input_size, hidden_size, batch_first=True)
    x = torch.randn(1, input_size)
    h_prev = torch.randn(1, hidden_size)

    print(f"weight_ih_l0 (r, z, n): {gru.weight_ih_l0.shape}")
    W_ir, W_iz, W_in = gru.weight_ih_l0.chunk(3)
    W_hr, W_hz, W_hn = gru.weight_hh_l0.chunk(3)
    b_ir, b_iz, b_in = gru.bias_ih_l0.chunk(3)
    b_hr, b_hz, b_hn = gru.bias_hh_l0.chunk(3)

    r = torch.sigmoid(x @ W_ir.T + b_ir + h_prev @ W_hr.T + b_hr)
    z = torch.sigmoid(x @ W_iz.T + b_iz + h_prev @ W_hz.T + b_hz)
    n = torch.tanh(x @ W_in.T + b_in + r * (h_prev @ W_hn.T + b_hn))
    h_new = (1 - z) * n + z * h_prev
    out, h_n = gru(x.unsqueeze(1), h_prev.unsqueeze(0))
    torch.testing.assert_close(h_new, h_n[0], rtol=1e-5, atol=1e-6)

    for label, value in (("r", r), ("z", z), ("n", n), ("h_new", h_new)):
        row = ", ".join(f"{item:.4f}" for item in value[0])
        print(f"{label}: [{row}]")
    print("assert_close(h_new, h_n[0]): OK")

    bias_ih_keep = gru.bias_ih_l0.clone()
    _, b_iz_keep, _ = bias_ih_keep.chunk(3)
    b_iz_keep.add_(10)
    z_keep = torch.sigmoid(
        x @ W_iz.T + b_iz_keep + h_prev @ W_hz.T + b_hz
    )
    h_keep = (1 - z_keep) * n + z_keep * h_prev
    z_row = ", ".join(f"{item:.6f}" for item in z_keep[0])
    prev_row = ", ".join(f"{item:.4f}" for item in h_prev[0])
    keep_row = ", ".join(f"{item:.4f}" for item in h_keep[0])
    print(f"z near 1: [{z_row}]")
    print(f"h_prev: [{prev_row}]  h_new: [{keep_row}]")
    print(f"max |h_new - h_prev|: {(h_keep - h_prev).abs().max():.6e}")


@torch.no_grad()
def gru_shapes():
    set_seed(0)
    N, L, input_size, hidden_size = 2, 5, 3, 4
    gru = nn.GRU(input_size, hidden_size, batch_first=True)
    x = torch.randn(N, L, input_size)
    output, h_n = gru(x)

    print(f"batch_first=True  input: {x.shape}")
    print(f"batch_first=True  output: {output.shape}")
    print(f"batch_first=True  h_n: {h_n.shape}")
    print(f"h_n[-1]: {h_n[-1].shape}")
    torch.testing.assert_close(
        output[:, -1], h_n[-1], rtol=1e-5, atol=1e-6
    )
    print("assert_close(output[:, -1], h_n[-1]): OK")

    gru_time_first = nn.GRU(input_size, hidden_size)
    gru_time_first.load_state_dict(gru.state_dict())
    x_time_first = x.transpose(0, 1)
    output_time_first, h_n_time_first = gru_time_first(x_time_first)
    print(f"batch_first=False input: {x_time_first.shape}")
    print(f"batch_first=False output: {output_time_first.shape}")
    print(f"batch_first=False h_n: {h_n_time_first.shape}")


def main():
    gru_one_step()
    print()
    gru_shapes()


if __name__ == "__main__":
    main()
