import torch
import torch.nn.functional as F


def soft_lookup(q, keys, values):
    scores = keys @ q
    weights = F.softmax(scores, dim=0)
    out = (weights * values).sum()
    return scores, weights, out


def hard_lookup(scores, values):
    return values[scores.argmax()]


def main():
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    keys = torch.tensor([[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0], [0.7, 0.7]])
    values = torch.tensor([10.0, 20.0, 30.0, 40.0])
    q = torch.tensor([1.0, 0.2])

    print(f"keys shape: {tuple(keys.shape)}")
    print(f"values shape: {tuple(values.shape)}")
    print(f"q shape: {tuple(q.shape)}")
    print(f"keys:\n{keys}")
    print(f"values: {values}")
    print(f"q: {q}")

    scores, weights, out = soft_lookup(q, keys, values)
    print(f"scores: {scores}")
    print(f"weights: {weights}")
    print(f"weights sum: {weights.sum().item():.4f}")
    print(f"soft out: {out.item():.4f}")
    in_range = (values.min() <= out) & (out <= values.max())
    print(f"soft out in value range: {in_range.item()}")

    best_key_index = scores.argmax()
    hard_out = hard_lookup(scores, values)
    print(f"best key index: {best_key_index.item()}")
    print(f"hard out: {hard_out.item():.4f}")

    one_hot = F.one_hot(scores.argmax(), num_classes=4).float()
    exact_matches = torch.equal((one_hot * values).sum(), hard_out)
    print(f"one-hot out equals hard out: {exact_matches}")


if __name__ == "__main__":
    main()
