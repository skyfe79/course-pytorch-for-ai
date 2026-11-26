import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from common.seed import set_seed
from s03_tokenizers.workbench.build import load_tokenizers
from s04_sentiment.l01_mean_pool import BagClassifier, load_reviews


def encode_batch(tok, texts):
    sequences = [
        torch.tensor(tok.encode(text), dtype=torch.long) for text in texts
    ]
    return pad_sequence(
        sequences, batch_first=True, padding_value=tok.pad_id
    )


def train_bag_model(tok):
    set_seed(0)
    rows = load_reviews(4000)
    ids = encode_batch(tok, [text for text, _ in rows])
    targets = torch.tensor([label for _, label in rows], dtype=torch.float)
    model = BagClassifier(len(tok), 16, tok.pad_id)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for _ in range(4):
        order = torch.randperm(len(rows))
        for batch in order.split(64):
            optimizer.zero_grad()
            loss = loss_fn(model(ids[batch]), targets[batch])
            loss.backward()
            optimizer.step()
    model.eval()
    with torch.no_grad():
        predictions = model(ids) > 0
        accuracy = (predictions == targets.bool()).float().mean()
    print(f"Training accuracy: {accuracy.item():.4f}")
    return model


def shuffle_within_length(ids, lengths):
    shuffled = ids.clone()
    for i, length in enumerate(lengths.tolist()):
        shuffled[i, :length] = ids[i, torch.randperm(length)]
    return shuffled


def shuffle_demo(model, tok):
    rows = load_reviews(4)
    ids = encode_batch(tok, [text for text, _ in rows])
    lengths = (ids != tok.pad_id).sum(1)
    shuffled_ids = shuffle_within_length(ids, lengths)
    print(f"Row 0 IDs before: {ids[0, :10].tolist()}")
    print(f"Row 0 IDs after:  {shuffled_ids[0, :10].tolist()}")
    pad_mask = ids == tok.pad_id
    unchanged = torch.equal(ids[pad_mask], shuffled_ids[pad_mask])
    print(f"Padding unchanged: {unchanged}")
    with torch.no_grad():
        probs = torch.sigmoid(model(ids))
        shuffled_probs = torch.sigmoid(model(shuffled_ids))
    print(f"Original probabilities: {probs}")
    print(f"Shuffled probabilities: {shuffled_probs}")
    torch.testing.assert_close(probs, shuffled_probs, rtol=1e-5, atol=1e-6)
    print("assert_close passed")


def opposite_sentiment_demo(model, tok):
    texts = ["지루하지 않고 재밌다", "재밌지 않고 지루하다"]
    sequences = [tok.encode(text) for text in texts]
    for text, sequence in zip(texts, sequences):
        print(f"Review {text!r} IDs: {sequence}")
    same_multiset = sorted(sequences[0]) == sorted(sequences[1])
    print(f"Same sorted IDs: {same_multiset}")
    ids = encode_batch(tok, texts)
    with torch.no_grad():
        probs = torch.sigmoid(model(ids))
    print(f"Pair probabilities: {probs[0]:.4f}, {probs[1]:.4f}")
    print(f"Pair probabilities equal: {torch.allclose(probs[0], probs[1])}")


def main():
    torch.set_printoptions(precision=4)
    tok = load_tokenizers()["ko_syllable"]
    model = train_bag_model(tok)
    shuffle_demo(model, tok)
    opposite_sentiment_demo(model, tok)


if __name__ == "__main__":
    main()
