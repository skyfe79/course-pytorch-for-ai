import torch
import torch.nn as nn

from common.seed import set_seed


class TinyLM(nn.Module):
    def __init__(self, vocab_size, d_model, tie=True):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        if tie:
            self.lm_head.weight = self.tok_emb.weight

    def forward(self, idx):
        return self.lm_head(self.tok_emb(idx))


def main():
    set_seed(1337)
    vocab_size = 69
    d_model = 192
    model = TinyLM(vocab_size, d_model)
    print(f"vocab_size: {vocab_size}, d_model: {d_model}")
    print(f"tok_emb.weight shape: {tuple(model.tok_emb.weight.shape)}")
    print(f"lm_head.weight shape: {tuple(model.lm_head.weight.shape)}")
    idx = torch.randint(0, vocab_size, (2, 8))
    logits = model(idx)
    print(f"logits shape: {tuple(logits.shape)}")


if __name__ == "__main__":
    main()
