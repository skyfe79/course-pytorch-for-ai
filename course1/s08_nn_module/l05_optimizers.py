import copy
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from common.seed import set_seed


MINIBATCH_EPOCHS = 80


def make_model():
    return nn.Sequential(nn.Linear(1, 16), nn.Tanh(), nn.Linear(16, 1))


def make_data():
    generator = torch.Generator().manual_seed(17)
    x = torch.rand(128, 1, generator=generator) * 4 - 2
    noise = torch.randn(128, 1, generator=generator) * 0.08
    y = torch.sin(2 * x) + 0.3 * x + noise
    return x, y


def train_by_hand(model, x, y, lr, epochs):
    loss_fn = nn.MSELoss()
    losses = []
    model.train()
    model.zero_grad()
    for _ in range(epochs):
        loss = loss_fn(model(x), y)
        loss.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= lr * p.grad
                p.grad.zero_()
        losses.append(loss.item())
    return losses


def train_with_sgd(model, x, y, lr, epochs):
    opt = torch.optim.SGD(model.parameters(), lr=lr)
    loss_fn = nn.MSELoss()
    losses = []
    model.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(model(x), y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def compare_loops():
    x, y = make_data()
    model = make_model()
    sgd_model = copy.deepcopy(model)
    epochs = 80
    hand_losses = train_by_hand(model, x, y, lr=0.1, epochs=epochs)
    sgd_losses = train_with_sgd(sgd_model, x, y, lr=0.1, epochs=epochs)

    print(f"{'epoch':>5}  {'by hand':>10}  {'SGD':>10}")
    for index in range(9, epochs, 10):
        print(
            f"{index + 1:5d}  {hand_losses[index]:10.6f}  "
            f"{sgd_losses[index]:10.6f}"
        )
    hand_tensor = torch.tensor(hand_losses)
    sgd_tensor = torch.tensor(sgd_losses)
    max_difference = (hand_tensor - sgd_tensor).abs().max().item()
    print(
        f"allclose={torch.allclose(hand_tensor, sgd_tensor)}  "
        f"max abs difference={max_difference:.3e}"
    )


def train_minibatch(model, opt, x, y, orders, batch_size):
    loss_fn = nn.MSELoss()
    losses = []
    model.train()
    for order in orders:
        total_loss = 0.0
        for start in range(0, len(order), batch_size):
            indices = order[start : start + batch_size]
            batch_x = x[indices]
            batch_y = y[indices]
            opt.zero_grad()
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(indices)
        losses.append(total_loss / len(order))
    return losses


def compare_sgd_adam():
    x, y = make_data()
    model_a = make_model()
    model_b = copy.deepcopy(model_a)
    generator = torch.Generator().manual_seed(23)
    orders = [
        torch.randperm(len(x), generator=generator)
        for _ in range(MINIBATCH_EPOCHS)
    ]
    sgd = torch.optim.SGD(model_a.parameters(), lr=0.1)
    adam = torch.optim.Adam(model_b.parameters(), lr=0.01)
    sgd_losses = train_minibatch(model_a, sgd, x, y, orders, batch_size=32)
    adam_losses = train_minibatch(model_b, adam, x, y, orders, batch_size=32)

    print(f"{'epoch':>5}  {'SGD (0.1)':>10}  {'Adam (0.01)':>12}")
    for index in range(9, MINIBATCH_EPOCHS, 10):
        print(
            f"{index + 1:5d}  {sgd_losses[index]:10.6f}  "
            f"{adam_losses[index]:12.6f}"
        )

    Path("outputs").mkdir(exist_ok=True)
    plot_path = Path("outputs/l05_sgd_vs_adam.png")
    fig, ax = plt.subplots(figsize=(7, 4))
    epochs = range(1, MINIBATCH_EPOCHS + 1)
    ax.plot(epochs, sgd_losses, label="SGD (lr=0.1)")
    ax.plot(epochs, adam_losses, label="Adam (lr=0.01)")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Mean training MSE")
    ax.set_yscale("log")
    ax.set_title("Same initial weights and minibatch order")
    ax.legend()
    fig.tight_layout()
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Saved plot: {plot_path}")
    return model_b, adam


def save_and_load(model, optimizer, x, epoch):
    print("model.state_dict():")
    for name, value in model.state_dict().items():
        print(f"  {name}: {tuple(value.shape)}")

    Path("checkpoints").mkdir(exist_ok=True)
    model_path = Path("checkpoints/l05_model.pt")
    torch.save(model.state_dict(), model_path)
    new = make_model()
    state = torch.load(model_path, weights_only=True, map_location="cpu")
    print(f"load_state_dict: {new.load_state_dict(state)}")
    model.eval()
    new.eval()
    with torch.no_grad():
        print(f"predictions allclose={torch.allclose(model(x), new(x))}")

    checkpoint_path = Path("checkpoints/l05_checkpoint.pt")
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "epoch": epoch,
        },
        checkpoint_path,
    )
    checkpoint = torch.load(
        checkpoint_path, weights_only=True, map_location="cpu"
    )
    restored_model = make_model()
    restored_adam = torch.optim.Adam(restored_model.parameters(), lr=0.01)
    restored_model.load_state_dict(checkpoint["model"])
    restored_adam.load_state_dict(checkpoint["optimizer"])
    print(f"Restored epoch: {checkpoint['epoch']}")
    print(f"Checkpoint keys: {list(checkpoint)}")

    whole_model_path = Path("checkpoints/l05_whole_model.pt")
    torch.save(model, whole_model_path)
    try:
        torch.load(whole_model_path)
    except Exception as error:
        print(f"{type(error).__name__}: {str(error).splitlines()[0]}")


def main():
    set_seed(0)
    compare_loops()
    print()
    model, optimizer = compare_sgd_adam()
    print()
    x, _ = make_data()
    save_and_load(model, optimizer, x, epoch=MINIBATCH_EPOCHS)


if __name__ == "__main__":
    main()
