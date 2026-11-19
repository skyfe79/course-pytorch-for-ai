import torch
from torch.utils.data import DataLoader

from s09_autoencoders.denoising_ae.model import DenoisingAE
from s09_autoencoders.denoising_ae.noise import (
    VAL_NOISE_SEED,
    make_val_noisy,
)
from s09_autoencoders.denoising_ae.train import config, load_splits

NOISE_STRENGTHS = (0.1, 0.3, 0.5, 0.7)


def pixel_mse_per_sample(a, b):
    return ((a - b) ** 2).flatten(1).mean(dim=1)


def evaluate_strength(model, clean_images, strength, seed=VAL_NOISE_SEED):
    noisy = make_val_noisy(clean_images, strength, seed)
    with torch.inference_mode():
        restored = model(noisy)
    return {
        "input_error": pixel_mse_per_sample(noisy, clean_images).mean().item(),
        "restored_error": pixel_mse_per_sample(
            restored, clean_images
        ).mean().item(),
    }


def load_val_images():
    _, val_set = load_splits()
    loader = DataLoader(val_set, batch_size=config["batch_size"])
    return torch.cat([images for images, _ in loader])


def load_model():
    model = DenoisingAE()
    model.load_state_dict(
        torch.load(config["checkpoint"], map_location="cpu", weights_only=True)
    )
    model.eval()
    return model


def main():
    model = load_model()
    clean_images = load_val_images()
    print(f"validation images: {len(clean_images)}")
    print("strength  input_error  restored_error  improved")
    all_passed = True
    for strength in NOISE_STRENGTHS:
        errors = evaluate_strength(model, clean_images, strength)
        passed = errors["restored_error"] < errors["input_error"]
        all_passed = all_passed and passed
        print(
            f"{strength:>8.1f}  {errors['input_error']:>11.4f}  "
            f"{errors['restored_error']:>14.4f}  {str(passed):>8}"
        )
    print(f"all strengths passed: {all_passed}")


if __name__ == "__main__":
    main()
