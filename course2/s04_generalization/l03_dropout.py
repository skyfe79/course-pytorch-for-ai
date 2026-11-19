import torch
from torch import nn

from common.seed import set_seed

config = {
    "seed": 0,
}


def show_modes():
    set_seed(config["seed"])
    x = torch.ones(1, 8)
    drop = nn.Dropout(p=0.5)
    drop.train()
    print(f"train mode: drop.training={drop.training}")
    for call in range(1, 4):
        print(f"call {call}: {drop(x)}")
    drop.eval()
    print(f"eval mode: drop.training={drop.training}")
    for call in range(1, 3):
        print(f"call {call}: {drop(x)}")


def main():
    show_modes()


if __name__ == "__main__":
    main()
