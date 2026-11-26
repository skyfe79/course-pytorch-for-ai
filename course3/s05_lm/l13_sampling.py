from pathlib import Path

import torch
import torch.nn.functional as F

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s05_lm.l09_get_batch import review_texts, build_stream
from s05_lm.l11_exposure_bias import BigramLM, train_model


@torch.no_grad()
def generate(
    model, idx, max_new_tokens, block_size, temperature=1.0,
    top_k=None, eos_id=None, generator=None,
):
    for _ in range(max_new_tokens):
        logits = model(idx[:, -block_size:])[:, -1, :]
        logits = logits / temperature
        if top_k is not None:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float("inf")
        probs = F.softmax(logits, dim=-1)
        nxt = torch.multinomial(probs, num_samples=1, generator=generator)
        idx = torch.cat((idx, nxt), dim=1)
        if eos_id is not None and nxt.item() == eos_id:
            break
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


@torch.no_grad()
def show_top_k(model, tok, idx, block_size):
    logits = model(idx[:, -block_size:])[:, -1, :]
    before = F.softmax(logits, dim=-1)
    v, _ = torch.topk(logits, min(5, logits.size(-1)))
    logits[logits < v[:, [-1]]] = -float("inf")
    after = F.softmax(logits, dim=-1)
    indices = before[0].topk(10).indices.tolist()
    print("\nTop-k filtering at Temperature 1.0, top_k=5:")
    print(f"{'Character':>12} {'Before':>12} {'After':>12}")
    for index in indices:
        char = tok.decode([index])
        print(
            f"{char!r:>12} {before[0, index].item():12.6f} "
            f"{after[0, index].item():12.6f}"
        )
    print(
        f"Probability sums: before={before.sum().item():.6f}, "
        f"after={after.sum().item():.6f}"
    )
    print(f"Exactly zero probabilities after: {(after == 0).sum().item()}")
    output = generate(
        model, idx, 200, block_size, temperature=1.0, top_k=5,
        generator=torch.Generator().manual_seed(1),
    )
    print("\nTop-k sampling:")
    print(tok.decode(output[0].tolist()))


def show_eos_stop(block_size):
    print("\nKorean review sampling:")
    tok = load_tokenizers()["ko_syllable"]
    stream = build_stream(tok, review_texts("data/nsmc_train.tsv"))
    print(f"Vocabulary size: {len(tok)}")
    print(f"Train tokens: {len(stream)}")
    model = BigramLM(len(tok))
    train_model(model, stream, 64, 32, torch.Generator().manual_seed(0))
    model.eval()
    idx = torch.tensor([[tok.bos_id]], dtype=torch.int64)
    lengths = []
    stopped_count = 0
    for seed in range(1, 6):
        output = generate(
            model, idx, 200, block_size, temperature=1.0, top_k=20,
            eos_id=tok.eos_id,
            generator=torch.Generator().manual_seed(seed),
        )
        length = output.size(1) - idx.size(1)
        ended_with_eos = output[0, -1].item() == tok.eos_id
        lengths.append(length)
        stopped_count += int(ended_with_eos)
        print(
            f"\nSeed {seed}: generated tokens={length}, "
            f"ended with EOS={ended_with_eos}"
        )
        print(tok.decode(output[0].tolist()))
    print(f"\nStopped at EOS: {stopped_count}/5")
    print(f"Mean generated length: {sum(lengths) / len(lengths):.2f}")

    output = generate(
        model, idx, 200, block_size, temperature=1.0, top_k=20,
        eos_id=None, generator=torch.Generator().manual_seed(1),
    )
    eos_count = (output == tok.eos_id).sum().item()
    print("\nWithout EOS stopping (seed 1):")
    print(f"Generated tokens: {output.size(1) - idx.size(1)}")
    print(f"EOS tokens in output: {eos_count}")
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
    show_top_k(model, tok, idx, block_size)
    show_eos_stop(block_size)


if __name__ == "__main__":
    main()
