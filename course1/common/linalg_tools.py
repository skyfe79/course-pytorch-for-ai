import numpy as np
import torch
from PIL import Image


def load_image_as_tensor(path):
    with Image.open(path) as image:
        array = np.array(image.convert("RGB"))
    return torch.from_numpy(array).permute(2, 0, 1).to(torch.float64) / 255


def center(X):
    mean = X.mean(dim=-2, keepdim=True)
    return X - mean, mean


def pca_fit(X, k):
    Xc, mean = center(X)
    U, S, Vh = torch.linalg.svd(Xc, full_matrices=False)
    n = X.shape[-2]
    explained = S**2 / (n - 1)
    components = Vh[..., :k, :]
    return mean, components, explained


def pca_project(X, mean, components):
    return (X - mean) @ components.mT


def pca_reconstruct(Z, mean, components):
    return Z @ components + mean


def svd_rank_k(A, k):
    U, S, Vh = torch.linalg.svd(A, full_matrices=False)
    return U[..., :k] * S[..., None, :k] @ Vh[..., :k, :]
