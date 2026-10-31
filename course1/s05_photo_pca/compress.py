import argparse
from pathlib import Path

import torch
from PIL import Image

from common.linalg_tools import load_image_as_tensor


def save_image(x, path):
    x = x.clamp(0, 1)
    array = (x * 255).round().to(torch.uint8).permute(1, 2, 0).numpy()
    Image.fromarray(array).save(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "path", nargs="?", default="assets/photos/gyeongbokgung_pond.jpg"
    )
    args = parser.parse_args()

    image = load_image_as_tensor(args.path)
    U, S, Vh = torch.linalg.svd(image, full_matrices=False)
    print(f"{image.shape=}")
    print(f"{U.shape=}")
    print(f"{S.shape=}")
    print(f"{Vh.shape=}")
    print(f"{S[0, :5]=}")
    print(f"{torch.allclose(U[0] * S[0] @ Vh[0], image[0])=}")

    H, W = image.shape[-2:]
    out = Path("outputs") / "compress"
    out.mkdir(parents=True, exist_ok=True)
    save_image(image, out / "original.png")
    print(f"saved {out / 'original.png'}")

    for k in (5, 20, 50):
        approx = U[..., :k] * S[..., None, :k] @ Vh[..., :k, :]
        print(f"{k=}, {approx.min()=}, {approx.max()=}")
        path = out / f"rank_{k}.png"
        save_image(approx, path)
        stored = 3 * (H + W + 1) * k
        original = 3 * H * W
        print(f"{k=}, {stored=}, {original=}, ratio={stored / original:.3f}")
        print(f"saved {path}")


if __name__ == "__main__":
    main()
