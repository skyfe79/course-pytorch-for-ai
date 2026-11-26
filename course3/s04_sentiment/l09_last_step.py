import torch
from torch import nn
from torch.nn.utils.rnn import (
    pack_padded_sequence,
    pad_packed_sequence,
    pad_sequence,
)

from common.seed import set_seed
from s03_tokenizers.l04_special_tokens import SPECIALS


PAD_ID = SPECIALS.index("<PAD>")


def build_batch():
    set_seed(0)
    seqs = [
        torch.tensor([5, 8, 9]),
        torch.tensor([4, 5, 6, 7, 8]),
        torch.tensor([6, 4]),
    ]
    lengths = torch.tensor([len(s) for s in seqs])
    padded = pad_sequence(
        seqs, batch_first=True, padding_value=PAD_ID
    )
    vocab_size, embed_dim, hidden_size = len(SPECIALS) + 6, 3, 4
    embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=PAD_ID)
    rnn = nn.RNN(embed_dim, hidden_size, batch_first=True)
    return embedding, rnn, padded, lengths


@torch.no_grad()
def gather_last_step():
    embedding, rnn, padded, lengths = build_batch()
    print(f"padded:\n{padded}")
    print(f"lengths: {lengths}")
    output, h_n = rnn(embedding(padded))
    idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, output.size(-1))
    print(f"output.shape: {output.shape}")
    print(f"idx.shape: {idx.shape}")
    last = output.gather(1, idx).squeeze(1)

    for i, length in enumerate(lengths.tolist()):
        same = torch.allclose(output[i, -1], last[i])
        result = "same" if same else "different"
        print(f"seq {i} (length {length}): {result}")

    torch.testing.assert_close(
        h_n[-1], output[:, -1], rtol=1e-5, atol=1e-6
    )
    print("assert_close(h_n[-1], output[:, -1]): OK")


@torch.no_grad()
def packed_last_step():
    embedding, rnn, padded, lengths = build_batch()
    embedded = embedding(padded)
    packed = pack_padded_sequence(
        embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
    )
    print(f"packed.sorted_indices: {packed.sorted_indices}")
    packed_output, h_n = rnn(packed)
    output, out_lengths = pad_packed_sequence(
        packed_output, batch_first=True
    )
    print(f"h_n[-1].shape: {h_n[-1].shape}")
    print(f"out_lengths: {out_lengths}")
    print(f"output.shape: {output.shape}")

    for i, length in enumerate(out_lengths.tolist()):
        if length < output.size(1):
            tail_max = output[i, length:].abs().max().item()
            print(f"output[{i}, {length}:] abs max: {tail_max:.6f}")


@torch.no_grad()
def compare_methods():
    embedding, rnn, padded, lengths = build_batch()
    rnn.eval()
    print(f"rnn.dropout: {rnn.dropout}")
    print(f"rnn.training: {rnn.training}")

    embedded = embedding(padded)
    output, _ = rnn(embedded)
    idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, output.size(-1))
    gathered = output.gather(1, idx).squeeze(1)

    packed = pack_padded_sequence(
        embedded, lengths.cpu(), batch_first=True, enforce_sorted=False
    )
    _, h_n = rnn(packed)
    packed_last = h_n[-1]
    torch.testing.assert_close(
        gathered, packed_last, rtol=1e-5, atol=1e-6
    )
    print("assert_close(gathered, packed_last): OK")


def main():
    gather_last_step()
    print()
    packed_last_step()
    print()
    compare_methods()


if __name__ == "__main__":
    main()
