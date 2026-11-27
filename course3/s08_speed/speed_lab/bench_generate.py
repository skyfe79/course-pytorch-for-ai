import torch

from common.seed import set_seed
from s07_gpt.mini_gpt.config import load_tokenizer
from s08_speed.l06_kv_cache import (
    ATOL,
    PROMPT,
    RTOL,
    check_logits,
    decode_step,
    load_model,
    prefill,
)


CHECK_TOKENS = 60


@torch.no_grad()
def check_cache_logits(model, ids, prompt_len):
    model = model.cpu().eval()
    ids = ids.cpu()
    checked_steps = check_logits(model, ids, prompt_len)
    print(
        f"PASS: cached logits match uncached logits | "
        f"checked steps {checked_steps} | rtol={RTOL:g} | atol={ATOL:g}"
    )
    uncached_logits = model(ids)[:, -1]
    logits, cache = prefill(model, ids[:, :prompt_len])
    for position in range(prompt_len, ids.size(1)):
        logits, cache = decode_step(
            model, ids[:, position : position + 1], position, cache
        )
    max_diff = (uncached_logits - logits).abs().max().item()
    print(f"max abs diff: {max_diff:.2e}")


@torch.no_grad()
def main():
    set_seed(0)
    model, _ = load_model()
    tok = load_tokenizer()
    prompt_ids = torch.tensor([tok.encode(PROMPT)], dtype=torch.long)
    ids = prompt_ids
    logits, cache = prefill(model, prompt_ids)
    for step in range(CHECK_TOKENS):
        next_id = logits.argmax(dim=-1, keepdim=True)
        ids = torch.cat([ids, next_id], dim=1)
        logits, cache = decode_step(
            model, next_id, prompt_ids.size(1) + step, cache
        )
    print("cached vs uncached logits (cpu)")
    check_cache_logits(model, ids, prompt_ids.size(1))


if __name__ == "__main__":
    main()
