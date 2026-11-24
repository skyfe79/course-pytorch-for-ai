import torch
import torch.nn.functional as F
from torch import nn


def show_import_names():
    print(f"{torch.nn is nn=}")
    print(f"{nn.__name__=}")
    print(f"{torch.nn.functional is F=}")
    print(f"{F.__name__=}")


def main():
    show_import_names()


if __name__ == "__main__":
    main()
