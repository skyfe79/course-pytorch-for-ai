import torch
import torch.nn.functional as F

from s06_attention.attention_lens.task import make_holdout
from s06_attention.attention_lens.train import load_model


def main():
    model = load_model()
    x, _, _ = make_holdout()
    x = x[:256]
    with torch.no_grad():
        q, k, v = model.qkv(x)
        manual, _ = model.attend(q, k, v)
        fused = F.scaled_dot_product_attention(
            q, k, v, dropout_p=0.0, is_causal=True
        )
        T = x.size(1)
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        masked = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=0.0
        )
        print(f"inputs: q={q.dtype}, k={k.dtype}, v={v.dtype}")
        print(
            f"outputs: manual={manual.dtype}, sdpa={fused.dtype}, "
            f"boolean mask={masked.dtype}"
        )
        diff = (manual - fused).abs().max().item()
        print(f"causal sdpa max abs diff: {diff:.8e}")
        torch.testing.assert_close(manual, fused, rtol=1.3e-6, atol=1e-5)
        print("causal sdpa: assert_close passed")
        mask_diff = (manual - masked).abs().max().item()
        print(f"boolean mask max abs diff: {mask_diff:.8e}")
        torch.testing.assert_close(manual, masked, rtol=1.3e-6, atol=1e-5)
        print("boolean mask: assert_close passed")
        fused_logits = model.out(model.proj(model.merge_heads(fused)))
        logits = model(x)
        print(
            f"logits: manual={logits.dtype}, sdpa={fused_logits.dtype}"
        )
        logits_diff = (logits - fused_logits).abs().max().item()
        print(f"logits max abs diff: {logits_diff:.8e}")
        torch.testing.assert_close(
            logits, fused_logits, rtol=1.3e-6, atol=1e-5
        )
        print("logits: assert_close passed")
        predictions_match = torch.equal(
            logits[:, -1].argmax(dim=-1),
            fused_logits[:, -1].argmax(dim=-1),
        )
        print(f"all last-position predictions match: {predictions_match}")


if __name__ == "__main__":
    main()
