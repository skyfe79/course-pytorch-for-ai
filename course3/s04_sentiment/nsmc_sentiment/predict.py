import torch

from common.device import get_device
from s04_sentiment.nsmc_sentiment.data import PAD_ID, TOKENIZER
from s04_sentiment.nsmc_sentiment.models import load_classifier


@torch.inference_mode()
def predict(model, tokenizer, review, device):
    ids = torch.tensor([tokenizer.encode(review)], dtype=torch.long)
    lengths = torch.tensor([ids.size(1)])
    mask = ids != PAD_ID
    ids = ids.to(device)
    mask = mask.to(device)
    logit = model(ids, mask, lengths)[0].item()
    return ("positive" if logit > 0 else "negative", logit)


def main():
    device = get_device()
    model = load_classifier("gru", device)
    reviews = [
        "정말 재미있고 감동적인 영화였다",
        "너무 지루하고 재미없는 최악의 영화",
        "배우 연기는 좋은데 이야기가 너무 지루했다",
        "👍👍 최고의 영화",
    ]
    for review in reviews:
        unk_count = TOKENIZER.encode(review).count(TOKENIZER.unk_id)
        sentiment, logit = predict(model, TOKENIZER, review, device)
        print(f"review: {review}")
        print(f"<UNK> count: {unk_count}")
        print(f"sentiment: {sentiment}, logit: {logit:.4f}")


if __name__ == "__main__":
    main()
