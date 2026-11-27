import torch


def show_finfo():
    print(
        f"{'dtype':<10} {'bits':>4} {'max':>12} "
        f"{'eps':>10} {'tiny':>10}"
    )
    for dtype in (torch.float32, torch.float16, torch.bfloat16):
        info = torch.finfo(dtype)
        name = str(dtype).removeprefix("torch.")
        print(
            f"{name:<10} {info.bits:>4} {info.max:>12.6g} "
            f"{info.eps:>10.4g} {info.tiny:>10.4g}"
        )


def show_fp16_examples():
    half = torch.float16
    one_plus = torch.tensor(1 + 1e-4, dtype=half)
    big = torch.tensor(70000.0, dtype=half)
    grad = torch.tensor(1e-8, dtype=half)
    scaled = torch.tensor(1e-8 * 65536, dtype=half)
    print(
        f"{'1 + 1e-4 in float16:':<28} {one_plus.item()} "
        f"(equal to 1: {(one_plus == 1).item()})"
    )
    print(f"{'Overflow (70000):':<28} {big.item()}")
    print(f"{'Underflow (1e-8):':<28} {grad.item()}")
    print(f"{'Scaled (1e-8 * 65536):':<28} {scaled.item()}")


def main():
    show_finfo()
    print()
    show_fp16_examples()


if __name__ == "__main__":
    main()
