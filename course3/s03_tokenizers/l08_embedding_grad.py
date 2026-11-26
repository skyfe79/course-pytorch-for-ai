import torch
import torch.nn.functional as F
from torch import nn

from common.seed import set_seed


def grad_rows_demo():
    set_seed(0)
    vocab = sorted(set("hello world"))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    ids = torch.tensor([stoi[ch] for ch in "hello"])
    V = len(vocab)
    d = 4
    emb = nn.Embedding(V, d)

    out = emb(ids).sum()
    out.backward()
    grad = emb.weight.grad

    print("Part A: gradient rows")
    print(f"Vocabulary: {vocab}")
    print(f"Input IDs ('hello'): {ids}")
    for ch in vocab:
        print(f"{ch!r}: {grad[stoi[ch]]}")
    print("Raw gradient tensor:")
    print(grad)

    used = [ch for ch in vocab if torch.any(grad[stoi[ch]] != 0)]
    unused = [ch for ch in vocab if torch.all(grad[stoi[ch]] == 0)]
    print(f"Non-zero rows: {used}")
    print(f"Exactly zero rows: {unused}")
    print(f"'l' row: {grad[stoi['l']]}")
    print(f"'h' row: {grad[stoi['h']]}")
    twice = torch.equal(grad[stoi["l"]], 2 * grad[stoi["h"]])
    print(f"'l' == 2 * 'h': {twice}")


def train_pairs(texts, stoi):
    pairs = [(a, b) for text in texts for a, b in zip(text, text[1:])]
    inputs = torch.tensor([stoi[a] for a, _ in pairs])
    targets = torch.tensor([stoi[b] for _, b in pairs])
    return inputs, targets


def cosine_table(weight, chars, stoi):
    idx = torch.tensor([stoi[ch] for ch in chars])
    rows = weight[idx]
    return F.cosine_similarity(rows.unsqueeze(1), rows.unsqueeze(0), dim=-1)


def print_table(table, chars):
    print(" " * 7 + " ".join(f"{ch!r:>8}" for ch in chars))
    for ch, row in zip(chars, table):
        values = " ".join(f"{value.item():8.4f}" for value in row)
        print(f"{ch!r:>6} {values}")


def cosine_training_demo():
    set_seed(0)
    texts = ["ax", "bx", "cy"]
    vocab = sorted(set("".join(texts)))
    stoi = {ch: i for i, ch in enumerate(vocab)}
    inputs, targets = train_pairs(texts, stoi)
    V2 = len(vocab)
    d2 = 4
    emb = nn.Embedding(V2, d2)
    head = nn.Linear(d2, V2)
    model = nn.Sequential(emb, head)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.3)
    chars = ["a", "b", "c", "x"]
    before = emb.weight.detach().clone()

    print("\nPart B: next-character training")
    print(f"Texts: {texts}")
    print(f"Vocabulary: {vocab}")
    print(f"Input IDs: {inputs}")
    print(f"Target IDs: {targets}")
    print("Shared context: 'a' -> 'x', 'b' -> 'x'; different: 'c' -> 'y'")
    print("Cosine similarity BEFORE:")
    print_table(cosine_table(before, chars, stoi), chars)

    with torch.no_grad():
        start_loss = F.cross_entropy(model(inputs), targets).item()
    for _ in range(250):
        optimizer.zero_grad()
        loss = F.cross_entropy(model(inputs), targets)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        end_loss = F.cross_entropy(model(inputs), targets).item()
    after = emb.weight.detach()

    print(f"Loss start: {start_loss:.4f}")
    print(f"Loss end: {end_loss:.4f}")
    print("Cosine similarity AFTER (250 SGD steps):")
    print_table(cosine_table(after, chars, stoi), chars)
    x = stoi["x"]
    print(f"'x' never used as input: {not torch.any(inputs == x).item()}")
    print(f"'x' row unchanged: {torch.equal(before[x], after[x])}")


def main():
    torch.set_printoptions(precision=4)
    torch.set_num_threads(1)
    grad_rows_demo()
    cosine_training_demo()


if __name__ == "__main__":
    main()
