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


class GRUClassifier(nn.Module):
    def __init__(self, vocab_size, d, hidden_size, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.gru = nn.GRU(d, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def last_step(self, ids, lengths):
        emb = self.embedding(ids)
        output, _ = self.gru(emb)
        lengths = lengths.to(output.device)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, output.size(-1))
        return output.gather(1, idx).squeeze(1)

    def forward(self, ids, mask, lengths):
        return self.linear(self.last_step(ids, lengths)).squeeze(-1)


class LSTMClassifier(nn.Module):
    def __init__(self, vocab_size, d, hidden_size, pad_id):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d, padding_idx=pad_id)
        self.lstm = nn.LSTM(d, hidden_size, batch_first=True)
        self.linear = nn.Linear(hidden_size, 1)

    def last_step(self, ids, lengths):
        emb = self.embedding(ids)
        output, _ = self.lstm(emb)
        lengths = lengths.to(output.device)
        idx = (lengths - 1).view(-1, 1, 1).expand(-1, 1, output.size(-1))
        return output.gather(1, idx).squeeze(1)

    def forward(self, ids, mask, lengths):
        return self.linear(self.last_step(ids, lengths)).squeeze(-1)


CLASSIFIERS = {
    "bag": BagOfEmbeddings,
    "gru": GRUClassifier,
    "lstm": LSTMClassifier,
}


def load_classifier(name, device):
    checkpoint = torch.load(
        f"checkpoints/s04_sentiment/nsmc_sentiment/{name}_best.pt",
        map_location=device,
        weights_only=True,
    )
    config = checkpoint["config"]
    model = CLASSIFIERS[name](**config)
    model.load_state_dict(checkpoint["model"])
    model.to(device)
    model.eval()
    return model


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
    gru = GRUClassifier(len(tokenizer), 64, 128, PAD_ID)
    gru.eval()
    with torch.no_grad():
        gru_logits = gru(ids, mask, lengths)
    print(f"GRU logits.shape: {gru_logits.shape}")
    lstm = LSTMClassifier(len(tokenizer), 64, 128, PAD_ID)
    lstm.eval()
    with torch.no_grad():
        lstm_logits = lstm(ids, mask, lengths)
    print(f"LSTM logits.shape: {lstm_logits.shape}")


if __name__ == "__main__":
    main()
