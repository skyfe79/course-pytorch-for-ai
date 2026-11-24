import torch
import torch.nn.functional as F
import torchvision
from torch import nn


def show_import_names():
    print(f"{torch.nn is nn=}")
    print(f"{nn.__name__=}")
    print(f"{torch.nn.functional is F=}")
    print(f"{F.__name__=}")


def show_packages_and_devices():
    print(f"{torch.__version__=}")
    print(f"{torchvision.__version__=}")
    print(f"{torchvision.__name__=}")
    print(f"{torch.cuda.__name__=}")
    print(f"{torch.mps.__name__=}")
    print(f"{torch.cuda.is_available()=}")
    print(f"{torch.backends.mps.is_available()=}")


def main():
    show_import_names()
    print()
    show_packages_and_devices()


if __name__ == "__main__":
    main()
