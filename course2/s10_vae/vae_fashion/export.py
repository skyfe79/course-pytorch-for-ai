from pathlib import Path

import torch

from s10_vae.vae_fashion import config
from s10_vae.vae_fashion.model import VAE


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


def main():
    payload = export_decoder(config.CHECKPOINT_PATH, EXPORT_PATH)
    print(
        f"source checkpoint: {config.CHECKPOINT_PATH} "
        f"({config.CHECKPOINT_PATH.stat().st_size} bytes)"
    )
    print(f"export: {EXPORT_PATH} ({EXPORT_PATH.stat().st_size} bytes)")
    for key, value in payload["config"].items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
