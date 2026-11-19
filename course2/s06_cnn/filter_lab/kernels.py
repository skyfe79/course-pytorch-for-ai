import torch


KERNELS: dict[str, torch.Tensor] = {
    "blur": torch.full((3, 3), 1 / 9, dtype=torch.float32),
    "edge_x": torch.tensor(
        [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=torch.float32
    ),
    "edge_y": torch.tensor(
        [[-1, -2, -1], [0, 0, 0], [1, 2, 1]], dtype=torch.float32
    ),
    "laplacian": torch.tensor(
        [[0, 1, 0], [1, -4, 1], [0, 1, 0]], dtype=torch.float32
    ),
}


def describe() -> None:
    for name, kernel in KERNELS.items():
        print(f"{name}:\n{kernel}")
        print(f"Sum: {kernel.sum().item() + 0.0:.4f}")


def main() -> None:
    describe()


if __name__ == "__main__":
    main()
