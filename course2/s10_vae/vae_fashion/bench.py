import argparse
import time

import torch

from s10_vae.vae_fashion.export import EXPORT_PATH, load_decoder


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def measure(decoder, z, device, repeats):
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    with torch.inference_mode():
        decoder(z)
        sync(device)
        t0 = time.perf_counter()
        for _ in range(repeats):
            decoder(z)
        sync(device)
        per_batch = (time.perf_counter() - t0) / repeats
        per_sample = per_batch / z.shape[0]
    return per_batch, per_sample


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    repeats = min(args.repeats, 10) if args.quick else args.repeats

    decoder, export_config = load_decoder(EXPORT_PATH)
    device = torch.device("cpu")
    generator = torch.Generator(device="cpu").manual_seed(0)
    z = torch.randn(
        1, export_config["latent_dim"], generator=generator, device=device
    )
    per_batch, per_sample = measure(decoder, z, device, repeats)
    print(f"batch_size: {z.shape[0]}")
    print(f"ms/batch: {per_batch * 1000:.3f}")
    print(f"ms/sample: {per_sample * 1000:.3f}")


if __name__ == "__main__":
    main()
