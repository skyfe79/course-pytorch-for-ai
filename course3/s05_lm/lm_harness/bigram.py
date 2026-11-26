import torch

from s05_lm.lm_harness.streams import load_stream


UNITS = ("en_char", "ko_syllable", "ko_jamo")


def train_bigram(stream, vocab_size, alpha=1.0):
    counts = torch.zeros(vocab_size, vocab_size, dtype=torch.float64)
    counts.index_put_(
        (stream[:-1], stream[1:]),
        torch.ones(len(stream) - 1, dtype=torch.float64),
        accumulate=True,
    )
    smoothed = counts + alpha
    probs = smoothed / smoothed.sum(dim=1, keepdim=True)
    return probs.log()


class BigramModel(torch.nn.Module):
    def __init__(self, log_probs):
        super().__init__()
        self.register_buffer("log_probs", log_probs)

    def forward(self, idx):
        return self.log_probs[idx]


def main():
    for unit in UNITS:
        tok, stream, _ = load_stream(unit, "train")
        vocab_size = len(tok)
        log_probs = train_bigram(stream, vocab_size)
        probs = log_probs.exp()
        rows_sum_to_one = torch.allclose(
            probs.sum(dim=1), torch.ones(vocab_size, dtype=torch.float64)
        )
        print(f"Unit: {unit}")
        print(f"  {'Vocabulary size:':<28} {vocab_size}")
        print(f"  {'Train stream length:':<28} {len(stream)}")
        print(f"  {'Table shape:':<28} {tuple(log_probs.shape)}")
        print(f"  {'Table cells:':<28} {log_probs.numel()}")
        print(f"  {'Every row sums to 1:':<28} {rows_sum_to_one}")
        print(f"  {'Minimum probability:':<28} {probs.min().item():.2e}")


if __name__ == "__main__":
    main()
