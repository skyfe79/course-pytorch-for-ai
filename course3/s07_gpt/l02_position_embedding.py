import torch
import torch.nn as nn

from common.seed import set_seed
from s07_gpt.l01_permutation import SelfAttention, permutation_check


class TinyAttentionModel(nn.Module):
    def __init__(self, vocab_size, block_size, d):
        super().__init__()
        self.block_size = block_size
        self.tok_emb = nn.Embedding(vocab_size, d)
        self.attn = SelfAttention(d)
        self.pos_emb = nn.Embedding(block_size, d)

    def forward(self, idx):
        T = idx.shape[1]
        pos = torch.arange(T, device=idx.device)
        h = self.tok_emb(idx) + self.pos_emb(pos)
        return self.attn(h)


def check_permutation(model, idx, perm):
    permuted_output, expected_output = permutation_check(model, idx, perm)
    max_abs_diff = (permuted_output - expected_output).abs().max().item()
    passed = torch.allclose(permuted_output, expected_output, atol=1e-6)
    return max_abs_diff, passed


@torch.no_grad()
def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, sci_mode=False)
    vocab_size, block_size, d = 65, 8, 16
    B, T = 1, 8
    idx = torch.randint(vocab_size, (B, T))
    perm = torch.randperm(T)
    model = TinyAttentionModel(vocab_size, block_size, d)
    print(f"idx: {idx}")
    print(f"perm: {perm}")
    print(f"output shape: {tuple(model(idx).shape)}")
    pos = torch.arange(T, device=idx.device)
    tok_emb = model.tok_emb(idx)
    pos_emb = model.pos_emb(pos)
    h = tok_emb + pos_emb
    print(f"tok_emb(idx) shape: {tuple(tok_emb.shape)}")
    print(f"pos_emb(pos) shape: {tuple(pos_emb.shape)}")
    print(f"sum shape: {tuple(h.shape)}")
    print(f"pos: {pos}")
    max_abs_diff, passed = check_permutation(model, idx, perm)
    print(f"max abs diff: {max_abs_diff:.8e}")
    print(f"allclose: {passed}")
    print(f"shuffled output matches: {passed}")

    long_idx = torch.randint(vocab_size, (B, block_size + 1))
    print(f"long_idx shape: {tuple(long_idx.shape)}")
    print(f"pos_emb rows: {model.pos_emb.num_embeddings}")
    try:
        model(long_idx)
    except IndexError as e:
        print(f"IndexError: {e}")
    print(f"largest position id: {block_size}; valid ids: 0..{block_size - 1}")


if __name__ == "__main__":
    main()
