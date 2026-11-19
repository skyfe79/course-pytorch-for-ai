import torch
from torch import nn

from s07_cifar10.cifar_classifier.config import Config, full_config


def conv_block(
    in_ch: int, out_ch: int, use_bn: bool = True,
) -> nn.Sequential:
    layers = [nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=not use_bn)]
    if use_bn:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class CifarCNN(nn.Module):
    def __init__(
        self, num_classes: int = 10, dropout_p: float = 0.0,
        use_batchnorm: bool = True,
    ) -> None:
        super().__init__()
        self.features = nn.Sequential(
            conv_block(3, 32, use_bn=use_batchnorm),
            nn.MaxPool2d(2),
            conv_block(32, 64, use_bn=use_batchnorm),
            nn.MaxPool2d(2),
            conv_block(64, 128, use_bn=use_batchnorm),
            nn.MaxPool2d(2),
        )
        with torch.no_grad():
            flat = self.features(torch.zeros(1, 3, 32, 32)).numel()
        layers = [nn.Flatten()]
        if dropout_p > 0:
            layers.append(nn.Dropout(dropout_p))
        layers.append(nn.Linear(flat, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def init_weights(module: nn.Module) -> None:
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
        if module.bias is not None:
            nn.init.zeros_(module.bias)


def build_model(cfg: Config) -> CifarCNN:
    model = CifarCNN(
        dropout_p=cfg.dropout_p, use_batchnorm=cfg.use_batchnorm,
    )
    if cfg.he_init:
        model.apply(init_weights)
    return model


def main() -> None:
    torch.manual_seed(0)
    model = build_model(Config())
    model.eval()
    x = torch.zeros(1, 3, 32, 32)
    with torch.no_grad():
        for layer in model.features:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
        for layer in model.classifier:
            x = layer(x)
            print(f"{layer.__class__.__name__}: {tuple(x.shape)}")
    assert tuple(x.shape) == (1, 10)
    torch.manual_seed(0)
    full = build_model(full_config())
    print(f"Baseline parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Full parameters: {sum(p.numel() for p in full.parameters())}")
    print(f"Full classifier: {full.classifier}")
    print(
        f"First conv weight std: "
        f"default={model.features[0][0].weight.std().item():.4f}, "
        f"He={full.features[0][0].weight.std().item():.4f}"
    )


if __name__ == "__main__":
    main()
