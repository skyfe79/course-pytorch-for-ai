import torch


def class_distribution(dataset):
    targets = getattr(dataset, "targets", None)
    if targets is None:
        targets = [label for _, label in dataset]
    labels = torch.as_tensor(targets, dtype=torch.long)
    counts = torch.bincount(labels, minlength=len(dataset.classes))
    return {
        name: counts[label].item()
        for label, name in enumerate(dataset.classes)
    }


def print_distribution(counts):
    total = sum(counts.values())
    name_width = max(len(name) for name in ["Class", "Total", *counts])
    count_width = max(len("Count"), len(str(total)))
    print(f"{'Class':<{name_width}}  {'Count':>{count_width}}  {'Percent':>10}")
    for name, count in counts.items():
        percentage = 100 * count / total if total else 0.0
        percentage_text = f"{percentage:.2f}%"
        print(
            f"{name:<{name_width}}  {count:>{count_width}}  "
            f"{percentage_text:>10}"
        )
    total_percentage = "100.00%" if total else "0.00%"
    print(
        f"{'Total':<{name_width}}  {total:>{count_width}}  "
        f"{total_percentage:>10}"
    )
