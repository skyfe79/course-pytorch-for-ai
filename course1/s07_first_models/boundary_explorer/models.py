import torch

from common.seed import set_seed


def decide(pred):
    return (pred > 0.5).long()


class LinearRegression:
    def __init__(self, in_features, num_classes, seed):
        set_seed(seed)
        self.num_classes = num_classes
        out_features = 1 if num_classes == 2 else num_classes
        self.W = (0.01 * torch.randn(in_features, out_features)).requires_grad_()
        self.b = torch.zeros(out_features, requires_grad=True)
        self.parameters = [self.W, self.b]

    def forward(self, X):
        return X @ self.W + self.b

    def target(self, y):
        if self.num_classes == 2:
            return y.float().reshape(-1, 1)
        return torch.eye(self.num_classes)[y]

    def scores(self, X):
        out = self.forward(X)
        if self.num_classes == 2:
            return torch.cat([torch.full_like(out, 0.5), out], dim=1)
        return out

    def predict_class(self, X):
        out = self.forward(X)
        if self.num_classes == 2:
            return decide(out).squeeze(1)
        return out.argmax(dim=1)
