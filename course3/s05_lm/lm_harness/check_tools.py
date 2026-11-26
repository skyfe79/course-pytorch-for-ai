import math

import torch

from s05_lm.lm_harness.lm_tools import get_batch, evaluate_bpc


def check_get_batch():
    stream = torch.arange(20)
    batch_size = 4
    block_size = 8
    generator = torch.Generator().manual_seed(0)
    x, y = get_batch(stream, batch_size, block_size, generator)
    print("Small stream:")
    print(f"  Stream: {stream.tolist()}")
    print(f"  x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
    for r in range(batch_size):
        print(f"  Row {r}: x = {x[r].tolist()}, y = {y[r].tolist()}")
    shifted = torch.equal(x[:, 1:], y[:, :-1])
    print(f"  y is x shifted one position left: {shifted}")


class TableModel(torch.nn.Module):
    def __init__(self, log_probs):
        super().__init__()
        self.log_probs = log_probs

    def forward(self, idx):
        return self.log_probs[idx]


def check_evaluate_bpc():
    names = ["<BOS>", "<EOS>", "a", "b"]
    bos_id = 0
    probs = torch.tensor(
        [
            [0.125, 0.125, 0.5, 0.25],
            [0.5, 0.25, 0.125, 0.125],
            [0.125, 0.25, 0.125, 0.5],
            [0.125, 0.5, 0.125, 0.25],
        ],
        dtype=torch.float64,
    )
    model = TableModel(probs.log())
    stream = torch.tensor([0, 2, 3, 1, 0, 3, 1], dtype=torch.int64)
    block_size = 4
    n_chars = (2 + 1) + (1 + 1)
    print("\nHand-computable BPC:")
    print(f"  Vocabulary: {list(enumerate(names))}")
    print(f"  Probability table: {probs.tolist()}")
    print(f"  Stream: {' '.join(names[i] for i in stream.tolist())}")
    for start in range(0, len(stream) - 1, block_size):
        y = stream[start + 1:start + block_size + 1]
        x = stream[start:start + len(y)]
        print(f"  Window at {start}: x = {x.tolist()}, y = {y.tolist()}")
        for target in y.tolist():
            status = "skipped as <BOS>" if target == bos_id else "scored"
            print(f"    Target {names[target]}: {status}")
    bits = 0.0
    scored_tokens = 0
    print("  prev -> next : p, bits")
    for prev, nxt in zip(stream[:-1].tolist(), stream[1:].tolist()):
        if nxt == bos_id:
            print(f"  {names[prev]} -> {names[nxt]} : skipped as <BOS>")
            continue
        p = probs[prev, nxt].item()
        cost = -math.log2(p)
        bits += cost
        scored_tokens += 1
        print(f"  {names[prev]} -> {names[nxt]} : {p}, {cost:g}")
    hand_bpc = bits / n_chars
    bpc = evaluate_bpc(model, stream, block_size, n_chars, bos_id=bos_id)
    print(f"  Total bits: {bits:g}")
    print(f"  Scored tokens: {scored_tokens}")
    print(f"  n_chars: {n_chars}")
    print(f"  Hand BPC (bits / n_chars): {hand_bpc:.12f}")
    print(f"  evaluate_bpc: {bpc:.12f}")
    print(f"  BPC values are close: {math.isclose(hand_bpc, bpc)}")


def main():
    check_get_batch()
    check_evaluate_bpc()


if __name__ == "__main__":
    main()
