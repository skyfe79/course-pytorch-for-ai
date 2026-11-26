import math

import torch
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


def main():
    set_seed(1337)
    torch.set_printoptions(precision=4, linewidth=100, sci_mode=False)
    print("== same inputs, dropout off ==")
    compare_with_sdpa()


if __name__ == "__main__":
    main()
