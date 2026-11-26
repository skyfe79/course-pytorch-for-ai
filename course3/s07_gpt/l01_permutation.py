import torch
import torch.nn as nn
import torch.nn.functional as F

from common.seed import set_seed


class SelfAttention(nn.Module):
    def __init__(self, C, causal=False):
        super().__init__()
        self.causal = causal
        self.q_proj = nn.Linear(C, C, bias=False)
        self.k_proj = nn.Linear(C, C, bias=False)
        self.v_proj = nn.Linear(C, C, bias=False)

    def forward(self, x):
        T, C = x.shape[-2:]
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)
        scores = q @ k.transpose(-2, -1) / C ** 0.5
        if self.causal:
            tril = torch.tril(torch.ones(T, T, device=x.device))
            scores = scores.masked_fill(tril == 0, float("-inf"))
        weights = F.softmax(scores, dim=-1)
        return weights @ v


@torch.no_grad()
def permutation_check(layer, x, perm):
    permuted_output = layer(x[:, perm])
    expected_output = layer(x)[:, perm]
    return permuted_output, expected_output


@torch.no_grad()
def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, sci_mode=False)
    B, T, C = 1, 6, 8
    x = torch.randn(B, T, C)
    attn = SelfAttention(C)
    perm = torch.randperm(T)
    permuted_output, expected_output = permutation_check(attn, x, perm)
    diff = (permuted_output - expected_output).abs().max().item()
    print(f"x shape: {tuple(x.shape)}")
    print(f"perm: {perm}")
    print(f"unmasked max abs diff: {diff:.8e}")
    torch.testing.assert_close(permuted_output, expected_output)
    print("unmasked assert_close passed")

    attn.causal = True
    order = torch.arange(T)
    swap_order = order.clone()
    swap_order[0], swap_order[1] = 1, 0
    x_swap = x[:, swap_order]
    output = attn(x)
    swapped_output = attn(x_swap)
    last_diff = (swapped_output[:, -1] - output[:, -1]).abs().max().item()
    print(f"original order: {order}")
    print(f"swapped order: {swap_order}")
    print(f"masked last position max abs diff: {last_diff:.8e}")
    torch.testing.assert_close(swapped_output[:, -1], output[:, -1])
    print("masked last position assert_close passed")
    for position in (0, 1):
        diff = (
            swapped_output[:, position] - output[:, position]
        ).abs().max().item()
        print(f"masked position {position} max abs diff: {diff:.8e}")


if __name__ == "__main__":
    main()
