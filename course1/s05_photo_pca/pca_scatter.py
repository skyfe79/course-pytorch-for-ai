import torch

from common.seed import set_seed


def main():
    set_seed(0)

    center_scale = 5.0
    noise_scale = 1.0
    n_per_cluster = 100
    centers = torch.randn(3, 10, dtype=torch.float64) * center_scale
    clusters = [
        centers[c]
        + torch.randn(n_per_cluster, 10, dtype=torch.float64) * noise_scale
        for c in range(3)
    ]
    X = torch.cat(clusters)
    labels = torch.arange(3).repeat_interleave(n_per_cluster)
    print(f"{X.shape=}")
    print(f"{labels.shape=}")
    print(f"{torch.bincount(labels)=}")


if __name__ == "__main__":
    main()
