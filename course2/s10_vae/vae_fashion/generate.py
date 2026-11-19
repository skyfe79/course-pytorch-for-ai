import argparse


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


def main():
    args = parse_args()
    print(f"seed: {args.seed}")
    print(f"n: {args.n}")
    print(f"out: {args.out}")


if __name__ == "__main__":
    main()
