import torch
import torch.nn.functional as F
from torch import nn

from common.seed import set_seed
from s04_sentiment.nsmc_sentiment.data import (
    PAD_ID,
    collate_fn,
    make_loaders,
)


class BagOfEmbeddings(nn.Module):
    def __init__(self, vocab_size, d, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.linear = nn.Linear(d, 1)

    def forward(self, ids, mask, lengths):
        emb = self.embedding(ids)
        m = mask.float()
        pooled = (emb * m[..., None]).sum(1) / m.sum(1, keepdim=True)
        return self.linear(pooled).squeeze(-1)


def main():
    set_seed(0)
    train_loader, _, tokenizer = make_loaders(batch_size=32)
    ids, mask, lengths, labels = next(iter(train_loader))
    model = BagOfEmbeddings(len(tokenizer), 64, PAD_ID)
    model.eval()
    text = "정말 재밌다"
    samples = [
        (torch.tensor(tokenizer.encode(review), dtype=torch.long), 0)
        for review in (text, text[::-1])
    ]
    order_ids, order_mask, order_lengths, _ = collate_fn(samples)
    with torch.no_grad():
        logits = model(ids, mask, lengths)
        loss = F.binary_cross_entropy_with_logits(logits, labels.float())
        order_logits = model(order_ids, order_mask, order_lengths)
    print(f"logits.shape: {logits.shape}")
    print(f"first logits: {[round(x, 4) for x in logits[:5].tolist()]}")
    print(f"untrained loss: {loss.item():.4f}")
    print(f"reviews: {text!r}, {text[::-1]!r}")
    print(f"order logits: {[round(x, 6) for x in order_logits.tolist()]}")
    equal = torch.allclose(order_logits[0], order_logits[1])
    print(f"order logits equal: {equal}")


if __name__ == "__main__":
    main()
