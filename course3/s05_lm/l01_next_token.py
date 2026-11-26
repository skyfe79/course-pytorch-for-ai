import math

import torch
import torch.nn.functional as F

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers


def next_token_log_probs(logits, targets):
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(1, targets[:, None]).squeeze(1)


def sentence_log_prob(logits, targets):
    return next_token_log_probs(logits, targets).sum()


def main():
    set_seed(0)
    tok = load_tokenizers()["en_char"]
    text = "to be"
    ids = torch.tensor(tok.encode(text), dtype=torch.long)
    inputs, targets = ids[:-1], ids[1:]

    print(f"Text: {text!r}")
    print(f"Positions: {len(inputs)} = {len(text)} - 1")
    print(f"Vocabulary size (classes per position): {len(tok)}")
    for t, (input_id, target_id) in enumerate(zip(inputs, targets)):
        input_char = tok.decode([input_id.item()])
        target_char = tok.decode([target_id.item()])
        print(f"t={t}  {input_char!r} -> {target_char!r}")

    logits = torch.randn(len(inputs), len(tok))
    print(f"Logits shape: {logits.shape}")
    picked = next_token_log_probs(logits, targets)
    for t, value in enumerate(picked):
        print(f"t={t}  next-token log-prob: {value.item():.4f}")
    total = sentence_log_prob(logits, targets)
    print(f"Sentence log-prob: {total.item():.4f}")

    negative_loss = -F.cross_entropy(logits, targets, reduction="sum")
    print(f"-cross_entropy(sum): {negative_loss.item():.4f}")
    matches = torch.allclose(total, negative_loss)
    print(f"Equals -cross_entropy(sum): {matches}")

    uniform = torch.zeros_like(logits)
    uniform_total = sentence_log_prob(uniform, targets)
    expected = len(targets) * -math.log(len(tok))
    print(f"Uniform sentence log-prob: {uniform_total.item():.4f}")
    print(f"T * (-ln V): {expected:.4f}")


if __name__ == "__main__":
    main()
