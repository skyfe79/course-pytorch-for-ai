import math

import torch

NOISE = 0.3
N_TRAIN = 20
TRAIN_SEED = 0
N_TEST = 200
TEST_SEED = 1


def true_fn(x):
    return torch.sin(math.pi * x)


def fresh_samples(n, seed, noise=NOISE):
    generator = torch.Generator().manual_seed(seed)
    slots = torch.arange(n, dtype=torch.float32).unsqueeze(1)
    x = 2 * (slots + torch.rand(n, 1, generator=generator)) / n - 1
    y = true_fn(x) + noise * torch.randn(
        n, 1, generator=generator, dtype=torch.float32
    )
    return x, y


def make_train(n=N_TRAIN, seed=TRAIN_SEED):
    return fresh_samples(n, seed)


def make_test(n=N_TEST, seed=TEST_SEED):
    generator = torch.Generator().manual_seed(seed)
    x = 2 * torch.rand(n, 1, generator=generator, dtype=torch.float32) - 1
    return x, true_fn(x)


if __name__ == "__main__":
    x, y = make_train()
    x_test, y_test = make_test()
    x_again, y_again = make_train()
    print(f"train shapes: x={x.shape}, y={y.shape}")
    print(f"test shapes: x={x_test.shape}, y={y_test.shape}")
    print(f"identical: {torch.equal(x, x_again) and torch.equal(y, y_again)}")
    print(f"first 3 train x: {x[:3, 0]}")
    print(f"first 3 fresh x (seed=2): {fresh_samples(3, seed=2)[0][:, 0]}")
