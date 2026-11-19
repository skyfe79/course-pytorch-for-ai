import torch
from torch import nn


class DeepSigmoidMLP(nn.Module):
    def __init__(
        self, depth=20, width=100, in_features=784, out_features=10,
        init_std=0.01,
    ):
        super().__init__()
        sizes = [in_features] + [width] * depth
        self.hidden = nn.ModuleList(
            nn.Sequential(nn.Linear(a, b), nn.Sigmoid())
            for a, b in zip(sizes[:-1], sizes[1:])
        )
        self.out = nn.Linear(width, out_features)
        self.init_std = init_std
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0.0, std=self.init_std)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = x.flatten(1)
        for block in self.hidden:
            x = block(x)
        return self.out(x)


def main():
    model = DeepSigmoidMLP()
    print(f"parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"output shape: {model(torch.zeros(2, 1, 28, 28)).shape}")


if __name__ == "__main__":
    main()
