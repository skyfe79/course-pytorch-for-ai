from pathlib import Path

import torch

from s10_digit_recognizer.model import load_checkpoint


CHECKPOINT_PATH = Path("checkpoints") / "best.pt"


def try_load_without_map_location(path):
    try:
        checkpoint = torch.load(path, weights_only=True)
    except RuntimeError as error:
        print(f"without map_location: {error}")
        return
    print(
        "without map_location: weights loaded on "
        f"{checkpoint['model']['1.weight'].device}"
    )


def main():
    try_load_without_map_location(CHECKPOINT_PATH)
    cpu_model = load_checkpoint(CHECKPOINT_PATH, device="cpu")
    print(
        "with map_location='cpu': weights loaded on "
        f"{next(cpu_model.parameters()).device}"
    )


if __name__ == "__main__":
    main()
