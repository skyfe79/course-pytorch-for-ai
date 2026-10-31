import argparse

import torch

from common.linalg_tools import load_image_as_tensor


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


if __name__ == "__main__":
    main()
