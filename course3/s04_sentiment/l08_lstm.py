import torch
from torch import nn

from common.seed import set_seed


@torch.no_grad()
def lstm_shapes():
    set_seed(0)
    N, L, input_size, hidden_size = 2, 5, 3, 4
    lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
    x = torch.randn(N, L, input_size)
    output, (h_n, c_n) = lstm(x)

    print(f"input:  {x.shape}")
    print(f"output: {output.shape}")
    print(f"h_n:    {h_n.shape}")
    print(f"c_n:    {c_n.shape}")

    lstm_stacked = nn.LSTM(
        input_size, hidden_size, num_layers=2, batch_first=True
    )
    output, (h_n, c_n) = lstm_stacked(x)
    print("num_layers=2")
    print(f"output: {output.shape}")
    print(f"h_n:    {h_n.shape}")
    print(f"c_n:    {c_n.shape}")


@torch.no_grad()
def last_step_vs_h_n():
    set_seed(0)
    N, L, input_size, hidden_size = 2, 5, 3, 4
    lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
    x = torch.randn(N, L, input_size)
    output, (h_n, c_n) = lstm(x)
    last_from_output = output[:, -1]
    last_from_hidden = h_n[-1]

    print(f"output[:, -1]: {last_from_output.shape}")
    print(f"h_n[-1]:       {last_from_hidden.shape}")
    torch.testing.assert_close(
        last_from_output, last_from_hidden, rtol=1e-5, atol=1e-6
    )
    print("assert_close(output[:, -1], h_n[-1]): OK")
    print(f"c_n[-1]:       {c_n[-1].shape}")
    print(f"max |c_n[-1] - h_n[-1]|: {(c_n[-1] - h_n[-1]).abs().max():.6f}")


def main():
    lstm_shapes()
    print()
    last_step_vs_h_n()


if __name__ == "__main__":
    main()
