import torch
from torch import nn


class DeepSigmoidMLP(nn.Module):
    def __init__(
        self, depth=20, width=100, in_features=784, out_features=10,
        init_std=0.01, *, init="small_normal", norm="none",
    ):
        super().__init__()
        if init not in ("small_normal", "he"):
            raise ValueError(f"Unknown init: {init}")
        if norm not in ("none", "batchnorm", "layernorm"):
            raise ValueError(f"Unknown norm: {norm}")
        sizes = [in_features] + [width] * depth
        self.hidden = nn.ModuleList()
        for a, b in zip(sizes[:-1], sizes[1:]):
            layers = [nn.Linear(a, b)]
            if norm == "batchnorm":
                layers.append(nn.BatchNorm1d(b))
            elif norm == "layernorm":
                layers.append(nn.LayerNorm(b))
            layers.append(nn.Sigmoid())
            self.hidden.append(nn.Sequential(*layers))
        self.out = nn.Linear(width, out_features)
        self.init_std = init_std
        self.init = init
        self.reset_parameters()

    def reset_parameters(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                if self.init == "he":
                    nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                else:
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
