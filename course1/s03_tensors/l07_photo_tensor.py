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


if __name__ == "__main__":
    main()
