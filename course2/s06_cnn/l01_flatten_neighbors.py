import torch
from torch import nn

from common.seed import set_seed


def flat_index(r, c, W=28):
    return r * W + c


def mlp_param_count(in_features, hidden=128):
    model = nn.Sequential(
        nn.Flatten(),
        nn.Linear(in_features, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 10),
    )
    return sum(p.numel() for p in model.parameters())


def main() -> None:
    H, W = 28, 28
    r, c = 10, 14
    center = flat_index(r, c, W)
    above = flat_index(r - 1, c, W)
    left = flat_index(r, c - 1, W)
    print(f"flat index ({r}, {c}): {center}")
    print(f"flat index ({r - 1}, {c}): {above}")
    print(f"flat index ({r}, {c - 1}): {left}")
    print(f"distance to above: {center - above}")
    print(f"distance to left: {center - left}")

    grid = torch.arange(H * W).reshape(H, W)
    print(f"grid[{r - 1}, {c}]: {grid[r - 1, c].item()}")
    print(f"grid[{r}, {c}]: {grid[r, c].item()}")
    above_matches = torch.equal(grid[r - 1, c], torch.tensor(above))
    center_matches = torch.equal(grid[r, c], torch.tensor(center))
    print(f"above matches flat_index: {above_matches}")
    print(f"center matches flat_index: {center_matches}")
    flat = grid.view(-1)
    print(f"flat lookup matches grid: {torch.equal(flat[grid[r, c]], grid[r, c])}")

    neighbors = {
        "above": (r - 1, c),
        "below": (r + 1, c),
        "left": (r, c - 1),
        "right": (r, c + 1),
    }
    distances = {
        name: abs(flat_index(r, c) - flat_index(*pos))
        for name, pos in neighbors.items()
    }
    print(f"neighbor distances: {distances}")

    for channels, height, width in [(1, 28, 28), (3, 32, 32), (3, 224, 224)]:
        in_features = channels * height * width
        print(
            f"shape: {(channels, height, width)}, in_features: {in_features:,}, "
            f"total params: {mlp_param_count(in_features):,}, "
            f"first-layer weights: {in_features * 128:,}"
        )
    assert mlp_param_count(784) == 784 * 128 + 128 + 128 * 10 + 10

    set_seed(0)
    x = torch.randn(1, 28, 28)
    x_shift = torch.roll(x, shifts=1, dims=-1)
    different = (x.flatten() != x_shift.flatten()).sum().item()
    print(f"different flattened positions after shift: {different} / {x.numel()}")


if __name__ == "__main__":
    main()
