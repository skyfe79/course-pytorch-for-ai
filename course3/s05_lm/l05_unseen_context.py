from pathlib import Path


def count_contexts(text, n):
    return {text[i:i + n] for i in range(len(text) - n + 1)}


def unseen_ratio(train_contexts, val_text, n):
    total = len(val_text) - n + 1
    unseen = sum(
        val_text[i:i + n] not in train_contexts for i in range(total)
    )
    return unseen / total


def first_unseen(train_contexts, val_text, n):
    for i in range(len(val_text) - n + 1):
        if val_text[i:i + n] not in train_contexts:
            return i


def show_example(train_text, val_text, n):
    i = first_unseen(count_contexts(train_text, n), val_text, n)
    start = val_text.rfind("\n", 0, i) + 1
    end = val_text.find("\n", i)
    print(f"\nFirst unseen {n}-character context in validation:")
    print(f"  position {i}: {val_text[i:i + n]!r}")
    print(f"  line: {val_text[start:end]!r}")


def main():
    train_text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    val_text = Path("data/shakespeare_val.txt").read_text(encoding="utf-8")
    V = len(set(train_text))
    print(f"V (distinct training characters): {V}")
    print(f"Train characters: {len(train_text):,}")
    print(f"Validation characters: {len(val_text):,}")

    print("\nTraining coverage and validation unseen occurrences:")
    print(
        f"{'n':>2} {'V**n':>15} {'Train distinct':>14} "
        f"{'Coverage':>12} {'Val unseen %':>13}"
    )
    distinct_rows = []
    for n in range(1, 7):
        train_contexts = count_contexts(train_text, n)
        val_contexts = count_contexts(val_text, n)
        possible = V**n
        seen = len(train_contexts)
        unseen = unseen_ratio(train_contexts, val_text, n)
        print(
            f"{n:2d} {possible:15,} {seen:14,} "
            f"{seen / possible:12.4%} {unseen:13.4%}"
        )
        missing = len(val_contexts - train_contexts)
        distinct_rows.append((n, len(val_contexts), missing))

    print("\nValidation distinct contexts:")
    print(
        f"{'n':>2} {'Val distinct':>14} {'Unseen distinct':>16} "
        f"{'Unseen %':>12}"
    )
    for n, total, missing in distinct_rows:
        print(f"{n:2d} {total:14,} {missing:16,} {missing / total:12.4%}")

    show_example(train_text, val_text, 4)


if __name__ == "__main__":
    main()
