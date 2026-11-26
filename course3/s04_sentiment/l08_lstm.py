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


def main():
    lstm_shapes()


if __name__ == "__main__":
    main()
