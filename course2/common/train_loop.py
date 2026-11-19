def fit(
    model, train_loader, val_loader, optimizer, step_fn, *,
    scheduler=None, epochs=1, device="cpu", run_dir=None,
):
    for epoch in range(epochs):
        model.train()
        for batch in train_loader:
            loss, metrics = step_fn(model, batch, device)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        model.eval()
        for batch in val_loader:
            loss, metrics = step_fn(model, batch, device)
