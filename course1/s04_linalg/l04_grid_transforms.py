import torch


def main():
    xs = torch.linspace(-1, 1, 11)
    X, Y = torch.meshgrid(xs, xs, indexing="xy")
    points = torch.stack([X.reshape(-1), Y.reshape(-1)], dim=1)
    print(f"{X.shape=}")
    print(f"{points.shape=}")
    print(f"{points[:3]=}")


if __name__ == "__main__":
    main()
