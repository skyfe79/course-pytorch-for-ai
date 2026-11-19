import torch
import torch.nn.functional as F
from torch import nn

DEGREE = 9
HIDDEN = 256


def poly_features(x, degree):
    return torch.cat([x ** k for k in range(1, degree + 1)], dim=1)


class PolyMLP(nn.Module):
    def __init__(self, degree=DEGREE, hidden=HIDDEN, dropout=0.0):
        super().__init__()
        self.degree = degree
        self.net = nn.Sequential(
            nn.Linear(degree, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x):
        return self.net(poly_features(x, self.degree))


def regression_step_fn(model, batch, device):
    x, y = batch
    x, y = x.to(device), y.to(device)
    pred = model(x)
    loss = F.mse_loss(pred, y)
    return loss, {}


if __name__ == "__main__":
    from common.seed import set_seed
    from s04_generalization.overfitting_lab.data import N_TRAIN, make_train

    set_seed(0)
    model = PolyMLP()
    x = torch.linspace(-1, 1, 5).unsqueeze(1)
    print(f"polynomial features shape: {poly_features(x, DEGREE).shape}")
    print(f"model output shape: {model(x).shape}")
    parameter_count = sum(p.numel() for p in model.parameters())
    print(f"parameters: {parameter_count}, training points: {N_TRAIN}")
    with torch.inference_mode():
        loss, _ = regression_step_fn(model, make_train(), "cpu")
    finite = torch.isfinite(loss).item()
    print(f"initial MSE: {loss.item():.6f}, finite: {finite}")
