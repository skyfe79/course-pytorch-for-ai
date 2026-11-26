import math

import torch

from common.seed import set_seed
from s05_lm.lm_harness.lm_tools import get_batch, evaluate_bpc, generate
from s05_lm.lm_harness.streams import load_stream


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


def check_real_streams():
    set_seed(0)
    for unit in ("en_char", "ko_syllable"):
        tok, stream, n_chars = load_stream(unit, "val")
        vocab_size = len(tok)
        print(f"\nReal stream: {unit} val")
        print(f"  Vocabulary size: {vocab_size}")
        print(f"  Stream length: {len(stream)}")
        print(f"  n_chars: {n_chars}")
        print(f"  UNK tokens: {(stream == tok.unk_id).sum().item()}")
        x, y = get_batch(stream, 4, 64, torch.Generator().manual_seed(0))
        print(f"  x shape: {tuple(x.shape)}, y shape: {tuple(y.shape)}")
        shifted = torch.equal(x[:, 1:], y[:, :-1])
        print(f"  y is x shifted one position left: {shifted}")
        log_probs = torch.full(
            (vocab_size, vocab_size), -math.log(vocab_size),
            dtype=torch.float64,
        )
        model = TableModel(log_probs)
        bos_id = tok.bos_id if unit != "en_char" else None
        bpc = evaluate_bpc(model, stream, 64, n_chars, bos_id=bos_id)
        print(f"  Uniform BPC: {bpc:.12f}")
        print(f"  log2 V: {math.log2(vocab_size):.12f}")
        close = math.isclose(bpc, math.log2(vocab_size), rel_tol=1e-9)
        print(f"  Uniform BPC is close to log2 V: {close}")
        if unit == "en_char":
            idx = torch.tensor([tok.encode("ROMEO:")], dtype=torch.int64)
            output = generate(
                model, idx, 40, 64,
                generator=torch.Generator().manual_seed(1),
            )
            print(f"  Output shape: {tuple(output.shape)}")
        else:
            idx = torch.tensor([[tok.bos_id]], dtype=torch.int64)
            output = generate(
                model, idx, 40, 64, eos_id=tok.eos_id,
                generator=torch.Generator().manual_seed(1),
            )
            print(f"  Generated length: {output.size(1) - idx.size(1)}")
            ended_with_eos = output[0, -1].item() == tok.eos_id
            print(f"  Ended with EOS: {ended_with_eos}")
        print(f"  Decoded text: {tok.decode(output[0].tolist())!r}")
    print("\nImported from lm_tools: get_batch, evaluate_bpc, generate")


def main():
    check_get_batch()
    check_evaluate_bpc()
    check_real_streams()


if __name__ == "__main__":
    main()
