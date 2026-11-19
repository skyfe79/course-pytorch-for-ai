import argparse
import hashlib
import math
from pathlib import Path

import torch
from torchvision.utils import save_image

from s10_vae.vae_fashion.export import EXPORT_PATH, load_decoder


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=16)
    parser.add_argument(
        "--out", type=str, default="outputs/vae_fashion/generated.png"
    )
    args = parser.parse_args()
    if args.n < 1:
        parser.error("--n must be at least 1")
    return args


def save_grid(images, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    columns = math.ceil(math.sqrt(images.shape[0]))
    save_image(images, out_path, nrow=columns)


def file_digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    args = parse_args()
    decoder, export_config = load_decoder(EXPORT_PATH)
    g = torch.Generator().manual_seed(args.seed)
    z = torch.randn(args.n, export_config["latent_dim"], generator=g)
    with torch.inference_mode():
        images = torch.sigmoid(decoder(z))
    out_path = Path(args.out)
    save_grid(images, out_path)
    print(f"model version: {export_config['model_version']}")
    print(f"seed: {args.seed}")
    print(f"n: {args.n}")
    print(f"saved: {out_path}")
    print(f"sha256: {file_digest(out_path)}")


if __name__ == "__main__":
    main()
