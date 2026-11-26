import math

import torch


BOS = "<BOS>"
EOS = "<EOS>"

TABLE = {
    BOS: {"a": 0.6, "b": 0.4},
    "a": {"a": 0.2, "b": 0.3, EOS: 0.5},
    "b": {"a": 0.5, "b": 0.3, EOS: 0.2},
}


def with_boundaries(text):
    return [BOS, *text, EOS]


def pairs(tokens):
    return zip(tokens[:-1], tokens[1:])


def prob_product(table, tokens, dtype):
    p = torch.tensor(1.0, dtype=dtype)
    for prev, cur in pairs(tokens):
        p *= table[prev][cur]
    return p


def log_prob_sum(table, tokens):
    return sum(math.log(table[prev][cur]) for prev, cur in pairs(tokens))


def show_table(table):
    print("Conditional probability table:")
    for prev, row in table.items():
        print(f"{prev!r}: {row}")


def show_short(table):
    text = "ab"
    tokens = with_boundaries(text)
    print(f"\nShort string: {text!r}")
    for prev, cur in pairs(tokens):
        print(f"P({cur!r} | {prev!r}) = {table[prev][cur]}")

    prefix = prob_product(table, [BOS, "a", "b"], torch.float32)
    full = prob_product(table, tokens, torch.float32)
    log_sum = log_prob_sum(table, tokens)
    recovered = math.exp(log_sum)
    print(f"Product without EOS (0.6 * 0.3): {prefix.item():.2f}")
    print(f"Product with EOS: {full.item():.6f}")
    print(f"Log-sum with EOS: {log_sum:.6f}")
    print(f"exp(log-sum): {recovered:.6f}")
    matches = math.isclose(full.item(), recovered, rel_tol=1e-6)
    print(f"Product equals exp(log-sum): {matches}")


def show_long(table):
    long_text = "ab" * 75
    tokens = with_boundaries(long_text)
    product32 = prob_product(table, tokens, torch.float32)
    product64 = prob_product(table, tokens, torch.float64)
    log_sum = log_prob_sum(table, tokens)
    print(f"\nLong string length: {len(long_text)}")
    print(f"Float32 product: {product32.item()}")
    print(f"Float64 product: {product64.item():.3e}")
    print(f"Log-sum: {log_sum:.4f}")


def show_half_power():
    product = torch.tensor(0.5, dtype=torch.float32) ** 150
    smallest = torch.tensor(2.0 ** -149, dtype=torch.float32)
    below_smallest = torch.tensor(2.0 ** -150, dtype=torch.float32)
    log_sum = 150 * math.log(0.5)
    print("\n150 tokens, each with probability 1/2:")
    print(f"Float32 (1/2)^150: {product.item()}")
    print(f"Smallest positive float32 (2^-149): {smallest.item():.3e}")
    print(f"Float32 2^-150: {below_smallest.item()}")
    print(f"Log-sum: {log_sum:.4f}; -150 * ln 2: {-150 * math.log(2):.4f}")


def main():
    show_table(TABLE)
    show_short(TABLE)
    show_long(TABLE)
    show_half_power()


if __name__ == "__main__":
    main()
