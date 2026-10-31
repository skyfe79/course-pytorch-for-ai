from pathlib import Path

import torch

from common.device import get_device
from s10_digit_recognizer.data import get_loaders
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


def compare_predictions(cpu_model, device_model, images, device):
    cpu_model.eval()
    device_model.eval()
    with torch.no_grad():
        cpu_logits = cpu_model(images)
        device_logits = device_model(images.to(device)).cpu()

    cpu_preds = cpu_logits.argmax(dim=1)
    device_preds = device_logits.argmax(dim=1)
    max_diff = (cpu_logits - device_logits).abs().max().item()
    same_preds = torch.equal(cpu_preds, device_preds)
    close = torch.allclose(cpu_logits, device_logits, atol=1e-4)

    print(f"CPU predictions: {cpu_preds[:10].tolist()}")
    print(f"Device predictions: {device_preds[:10].tolist()}")
    print(f"max logit difference: {max_diff:.2e}")
    print(f"predictions match: {same_preds} ({cpu_preds.numel()} images)")
    print(f"logits close (atol=1e-4): {close}")
    return same_preds and close


def main():
    try_load_without_map_location(CHECKPOINT_PATH)
    cpu_model = load_checkpoint(CHECKPOINT_PATH, device="cpu")
    print(
        "with map_location='cpu': weights loaded on "
        f"{next(cpu_model.parameters()).device}"
    )
    device = get_device()
    device_model = load_checkpoint(CHECKPOINT_PATH, device=device)
    _, _, test_loader, _, _ = get_loaders()
    images, _ = next(iter(test_loader))
    compare_predictions(cpu_model, device_model, images, device)


if __name__ == "__main__":
    main()
