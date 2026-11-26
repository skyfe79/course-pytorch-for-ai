import torch

from common.seed import set_seed


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)

    for d in [16, 64, 256]:
        q = torch.randn(10000, d)
        k = torch.randn(10000, d)
        score = (q * k).sum(dim=-1)
        print(f"d={d}  score var={score.var().item():.2f}")


if __name__ == "__main__":
    main()
