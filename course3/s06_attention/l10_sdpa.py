import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from common.device import get_device
from common.seed import set_seed


def attention(q, k, v):
    T, d = q.shape[-2:]
    scores = q @ k.transpose(-2, -1) / math.sqrt(d)
    tril = torch.tril(torch.ones(T, T, device=q.device))
    scores = scores.masked_fill(tril == 0, float("-inf"))
    weights = F.softmax(scores, dim=-1)
    return weights @ v


def compare_with_sdpa():
    B, h, T, d = 2, 4, 8, 16
    q = torch.randn(B, h, T, d, device="cpu", dtype=torch.float32)
    k = torch.randn(B, h, T, d, device="cpu", dtype=torch.float32)
    v = torch.randn(B, h, T, d, device="cpu", dtype=torch.float32)
    manual = attention(q, k, v)
    fused = F.scaled_dot_product_attention(
        q, k, v, dropout_p=0.0, is_causal=True
    )
    print(f"inputs: q={q.dtype}, k={k.dtype}, v={v.dtype}")
    print(f"outputs: manual={manual.dtype}, sdpa={fused.dtype}")
    print(f"cpu max abs diff: {(manual - fused).abs().max().item():.8e}")
    torch.testing.assert_close(manual, fused, rtol=1.3e-6, atol=1e-5)
    print("assert_close passed")

    device = get_device()
    if device.type != "cpu":
        q_device, k_device, v_device = (x.to(device) for x in (q, k, v))
        manual_device = attention(q_device, k_device, v_device)
        fused_device = F.scaled_dot_product_attention(
            q_device, k_device, v_device, dropout_p=0.0, is_causal=True
        )
        diff = (manual_device - fused_device).abs().max().item()
        print(f"{device} max abs diff: {diff:.8e}")
    else:
        print("accelerator comparison skipped")

    try:
        torch.testing.assert_close(manual, fused.double())
    except AssertionError as error:
        print(f"AssertionError: {str(error).splitlines()[0]}")


def compare_masks():
    set_seed(1337)
    T, E = 3, 4
    mask = torch.tensor(
        [[True, False, False], [True, True, False], [False, True, True]]
    )
    print(f"mask:\n{mask.int()}")
    mha = nn.MultiheadAttention(E, num_heads=1, batch_first=True)
    x = torch.randn(1, T, E)
    with torch.no_grad():
        w_q, w_k, w_v = mha.in_proj_weight.chunk(3)
        b_q, b_k, b_v = mha.in_proj_bias.chunk(3)
        q = F.linear(x, w_q, b_q)
        k = F.linear(x, w_k, b_k)
        v = F.linear(x, w_v, b_v)
        out_sdpa = mha.out_proj(
            F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        )
        out_mha, weights = mha(x, x, x, attn_mask=mask, need_weights=True)
        out_mha_fixed, weights_fixed = mha(
            x, x, x, attn_mask=~mask, need_weights=True
        )
        same_mask = torch.allclose(out_sdpa, out_mha, atol=1e-6)
        fixed_mask = torch.allclose(out_sdpa, out_mha_fixed, atol=1e-6)
        diff = (out_sdpa - out_mha).abs().max().item()
        diff_fixed = (out_sdpa - out_mha_fixed).abs().max().item()
        print(f"same mask match: {same_mask}, max abs diff: {diff:.8e}")
        print(
            f"inverted mask match: {fixed_mask}, "
            f"max abs diff: {diff_fixed:.8e}"
        )
        print(f"MHA weights with mask:\n{weights[0]}")
        print(f"MHA weights with ~mask:\n{weights_fixed[0]}")


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    print("== same inputs, dropout off ==")
    compare_with_sdpa()
    print()
    print("== boolean mask meanings ==")
    compare_masks()


if __name__ == "__main__":
    main()
