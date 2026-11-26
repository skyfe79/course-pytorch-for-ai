import torch


N_KEYS = 8
N_VALUES = 8
N_PAIRS = 6
SEQ_LEN = N_PAIRS + 1
VOCAB_SIZE = N_KEYS * N_VALUES + N_KEYS
TRAIN_SEED = 0
HOLDOUT_SEED = 1
HOLDOUT_SIZE = 2000


def make_batch(batch_size, generator):
    keys = torch.rand(batch_size, N_KEYS, generator=generator).argsort(dim=1)
    keys = keys[:, :N_PAIRS]
    values = torch.randint(
        N_VALUES, (batch_size, N_PAIRS), generator=generator
    )
    answer_pos = torch.randint(N_PAIRS, (batch_size,), generator=generator)
    index = answer_pos.unsqueeze(1)
    query_keys = keys.gather(1, index)
    pairs = keys * N_VALUES + values
    queries = N_KEYS * N_VALUES + query_keys
    x = torch.cat((pairs, queries), dim=1)
    y = values.gather(1, index).squeeze(1)
    return x, y, answer_pos


def make_holdout():
    generator = torch.Generator().manual_seed(HOLDOUT_SEED)
    return make_batch(HOLDOUT_SIZE, generator)


def describe(tokens):
    parts = []
    for token in tokens:
        token = int(token)
        if token < N_KEYS * N_VALUES:
            parts.append(f"k{token // N_VALUES}:{token % N_VALUES}")
        else:
            parts.append(f"?k{token - N_KEYS * N_VALUES}")
    return " ".join(parts)


def main():
    generator = torch.Generator().manual_seed(TRAIN_SEED)
    x, y, answer_pos = make_batch(4, generator)
    for tokens, value, pos in zip(x, y, answer_pos):
        print(
            f"{describe(tokens)}  answer: {value.item()}, "
            f"answer position: {pos.item()}"
        )
    print(f"x shape: {tuple(x.shape)}")
    print(f"y shape: {tuple(y.shape)}")
    print(f"answer_pos shape: {tuple(answer_pos.shape)}")
    holdout_x, holdout_y, holdout_pos = make_holdout()
    print(f"holdout size: {holdout_x.size(0)}")
    print(f"chance: 1/{N_VALUES} = {1 / N_VALUES:.3f}")
    answer_tokens = holdout_x.gather(1, holdout_pos.unsqueeze(1)).squeeze(1)
    query_keys = holdout_x[:, -1] - N_KEYS * N_VALUES
    keys_match = (answer_tokens // N_VALUES == query_keys).all().item()
    values_match = (answer_tokens % N_VALUES == holdout_y).all().item()
    print(f"all answer keys match query keys: {keys_match}")
    print(f"all answer values match y: {values_match}")


if __name__ == "__main__":
    main()
