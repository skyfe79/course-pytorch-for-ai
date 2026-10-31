from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image


def main():
    img = Image.open("assets/photos/gyeongbokgung_pond.jpg").convert("RGB")
    arr = np.array(img)
    t = torch.from_numpy(arr)

    print(f"{t.shape=}")
    print(f"{t.dtype=}")
    print(f"{t.min()=}")
    print(f"{t.max()=}")
    print(f"{np.shares_memory(arr, t.numpy())=}")

    x = t.float() / 255
    print(f"{x.dtype=}")
    print(f"{x.min()=}")
    print(f"{x.max()=}")

    chw = t.permute(2, 0, 1)
    print(f"{chw.shape=}")

    view = chw[:, 120:360, 160:480]
    print(f"{view.shape=}")

    view[:, 0, 0] = 0
    print(f"{chw[:, 120, 160]=}")

    crop = view.clone()
    crop[:, 0, 0] = 255
    print(f"{crop[:, 0, 0]=}, {chw[:, 120, 160]=}")

    flipped = torch.flip(chw, dims=[2])
    print(f"{flipped.shape=}")

    fig, axes = plt.subplots(1, 3)
    axes[0].imshow(chw.permute(1, 2, 0))
    axes[0].set_title("original")
    axes[1].imshow(crop.permute(1, 2, 0))
    axes[1].set_title("crop")
    axes[2].imshow(flipped.permute(1, 2, 0))
    axes[2].set_title("flip")

    Path("outputs").mkdir(exist_ok=True)
    fig.savefig("outputs/l07_photo_tensor.png")
    plt.show()


if __name__ == "__main__":
    main()
