import torch


def flat_index(r, c, W=28):
    return r * W + c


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


if __name__ == "__main__":
    main()
