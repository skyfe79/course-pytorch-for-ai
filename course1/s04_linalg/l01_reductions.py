import torch


def main():
    x = torch.tensor([[1., 2., 3.], [4., 5., 6.]])
    print(f"{x.shape=}")

    print(f"{x * 2=}")
    print(f"{x + 1=}")
    print(f"{(x * 2).shape=}")

    print(f"{x.sum()=}")
    print(f"{x.mean()=}")
    print(f"{x.std()=}")

    print(f"{x.sum(dim=0)=}")
    print(f"{x.sum(dim=0).shape=}")
    print(f"{x.sum(dim=1)=}")
    print(f"{x.sum(dim=1).shape=}")

    print(f"{x.mean(dim=0)=}")
    print(f"{x.std(dim=0)=}")

    scores = torch.tensor([[0.1, 2.0, 0.3], [1.5, 0.2, 0.9]])
    values, indices = scores.max(dim=1)
    print(f"{values=}")
    print(f"{indices=}")

    print(f"{scores.argmax(dim=1)=}")

    labels = torch.tensor([0, 2, 1, 2, 2, 0, 1, 2])
    preds = torch.tensor([0, 2, 2, 2, 1, 0, 1, 1])
    print(f"{torch.bincount(labels, minlength=3)=}")
    print(f"{torch.bincount(preds, minlength=3)=}")

    few = torch.tensor([0, 1, 1, 0])
    print(f"{torch.bincount(few)=}")
    print(f"{torch.bincount(few, minlength=3)=}")

    print(f"{preds == labels=}")
    acc = (preds == labels).float().mean()
    print(f"{acc=}")


if __name__ == "__main__":
    main()
