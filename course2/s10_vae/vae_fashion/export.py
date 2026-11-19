import argparse
import subprocess
import sys
from pathlib import Path

import torch

from s10_vae.vae_fashion import config
from s10_vae.vae_fashion.model import Decoder, VAE


MODEL_VERSION = "vae_fashion-decoder-v1"
EXPORT_PATH = Path("checkpoints") / "vae_fashion" / "decoder.pt"


def build_export_config():
    return {
        "latent_dim": config.LATENT_DIM,
        "beta": config.BETA,
        "seed": config.SEED,
        "model_version": MODEL_VERSION,
    }


def export_decoder(checkpoint_path, out_path):
    model = VAE()
    state_dict = torch.load(
        checkpoint_path, map_location="cpu", weights_only=True
    )
    model.load_state_dict(state_dict)
    payload = {
        "state_dict": model.decoder.state_dict(),
        "config": build_export_config(),
    }
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    return payload


def load_decoder(path):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    export_config = payload["config"]
    if export_config["model_version"] != MODEL_VERSION:
        raise ValueError(
            f"Unsupported model version: {export_config['model_version']!r}; "
            f"expected {MODEL_VERSION!r}"
        )
    decoder = Decoder(latent_dim=export_config["latent_dim"])
    decoder.load_state_dict(payload["state_dict"])
    decoder.eval()
    return decoder, export_config


def verify_export(path):
    decoder, export_config = load_decoder(path)
    with torch.inference_mode():
        z = torch.randn(4, export_config["latent_dim"])
        logits = decoder(z)
    assert logits.shape == config.logits_shape(4), tuple(logits.shape)
    for key, value in export_config.items():
        print(f"loaded {key}: {value}")
    print(f"output shape: {tuple(logits.shape)}")
    print(f"device: {logits.device}")
    training_modules = (
        "s10_vae.vae_fashion.train",
        "s10_vae.vae_fashion.loss",
        "common.train_loop",
    )
    loaded = [name for name in training_modules if name in sys.modules]
    assert not loaded, f"Training modules loaded: {loaded}"
    print("training modules loaded: none")
    print("Export verification passed.")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        verify_export(EXPORT_PATH)
        return
    payload = export_decoder(config.CHECKPOINT_PATH, EXPORT_PATH)
    print(
        f"source checkpoint: {config.CHECKPOINT_PATH} "
        f"({config.CHECKPOINT_PATH.stat().st_size} bytes)"
    )
    print(f"export: {EXPORT_PATH} ({EXPORT_PATH.stat().st_size} bytes)")
    for key, value in payload["config"].items():
        print(f"{key}: {value}")
    sys.stdout.flush()
    subprocess.run(
        [sys.executable, "-m", "s10_vae.vae_fashion.export", "--verify"],
        check=True,
    )


if __name__ == "__main__":
    main()
