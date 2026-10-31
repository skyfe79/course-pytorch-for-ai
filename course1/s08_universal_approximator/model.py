from torch import nn


HIDDEN_WIDTH = 64
ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


class MLP(nn.Module):
    def __init__(self, width=HIDDEN_WIDTH, depth=2, activation="tanh"):
        super().__init__()
        layers = []
        input_width = 1
        for _ in range(depth):
            layers.append(nn.Linear(input_width, width))
            layers.append(ACTIVATIONS[activation]())
            input_width = width
        layers.append(nn.Linear(input_width, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
