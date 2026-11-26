from pathlib import Path

import torch
import torch.nn.functional as F

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.l11_exposure_bias import BigramLM, train_model


@torch.no_grad()
def generate(
    model, idx, max_new_tokens, block_size, temperature=1.0,
    generator=None,
):
    for _ in range(max_new_tokens):
        logits = model(idx[:, -block_size:])[:, -1, :]
        logits = logits / temperature
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat((idx, nxt), dim=1)
    return idx


def train_english():
    tok = load_tokenizers()["en_char"]
    text = Path("data/shakespeare_train.txt").read_text(encoding="utf-8")
    stream = torch.tensor(tok.encode(text), dtype=torch.int64)
    print(f"Vocabulary size: {len(tok)}")
    print(f"Train tokens: {len(stream)}")
    model = BigramLM(len(tok))
    train_model(model, stream, 64, 32, torch.Generator().manual_seed(0))
    model.eval()
    return model, tok


@torch.no_grad()
def show_one_step(model, tok, idx, block_size):
    logits = model(idx[:, -block_size:])[:, -1, :]
    probs = F.softmax(logits, dim=-1)
    print(f"Last-position logits shape: {tuple(logits.shape)}")
    print("Top 5 next characters:")
    values, indices = probs[0].topk(5)
    for value, index in zip(values.tolist(), indices.tolist()):
        print(f"  {tok.decode([index])!r}: {value:.6f}")
    nxt = torch.multinomial(
        probs, num_samples=1, generator=torch.Generator().manual_seed(1)
    )
    print(f"Sampled next token: {nxt.item()} ({tok.decode([nxt.item()])!r})")


def show_plain_sampling(model, tok, idx, block_size):
    output = generate(
        model, idx, 200, block_size,
        generator=torch.Generator().manual_seed(1),
    )
    print("\nPlain sampling:")
    print(f"Output shape: {tuple(output.shape)}")
    print(tok.decode(output[0].tolist()))


def compare_temperatures(model, tok, idx, block_size):
    for temperature in [0.5, 1.0, 1.5]:
        output = generate(
            model, idx, 200, block_size, temperature=temperature,
            generator=torch.Generator().manual_seed(1),
        )
        generated = tok.decode(output[0, idx.size(1):].tolist())
        print(f"\nTemperature {temperature}")
        print(f"Distinct generated characters: {len(set(generated))}")
        print(tok.decode(output[0].tolist()))


def main():
    set_seed(0)
    block_size = 32
    model, tok = train_english()
    prompt = "ROMEO:"
    idx = torch.tensor([tok.encode(prompt)], dtype=torch.int64)
    print(f"\nPrompt: {prompt!r}")
    print(f"Prompt shape: {tuple(idx.shape)}")
    show_one_step(model, tok, idx, block_size)
    show_plain_sampling(model, tok, idx, block_size)
    compare_temperatures(model, tok, idx, block_size)


if __name__ == "__main__":
    main()
