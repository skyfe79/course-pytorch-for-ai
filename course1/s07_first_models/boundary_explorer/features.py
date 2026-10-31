import torch


def add_quadratic_features(X):
    x = X[:, 0]
    y = X[:, 1]
    return torch.stack([x, y, x**2, x * y], dim=1)
