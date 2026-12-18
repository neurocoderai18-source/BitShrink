import time
from pathlib import Path
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from .core import DEVICE, ROOT, build, data, split, forward, predict, restore, save


def fit(model, x, y, fit_ids, val_ids, seed, path, bits=None, tune=False):
    if tune:
        torch.manual_seed(seed)
    batches = DataLoader(fit_ids, batch_size=128, shuffle=True)
    model.to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=.0001 if tune else .001)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    best = -1
    start = time.perf_counter()
    for epoch in range(1, 4 if tune else 16):
        model.train()
        total = 0
        for idx in batches:
            optimizer.zero_grad()
            loss = loss_fn(forward(model, x[idx], bits), y[idx])
            loss.backward()
            optimizer.step()
            total += loss.detach()*len(idx)
        pred, _ = predict(model, x[val_ids], bits)
        score = 100*(pred == y[val_ids].cpu()).sum().item()/len(val_ids)
        if tune or score > best:
            save(model, path)
            best = score
        history.append(dict(epoch=epoch, loss=total.item()/len(fit_ids), validation=score,
                            seconds=time.perf_counter()-start, device=DEVICE))
    return pd.DataFrame(history)


def train_case(case, seeds, reuse=True, baseline_only=False):
    images, labels, _ = data(case)
    fit_ids, val_ids = split(len(labels))
    images, labels = images.to(DEVICE), labels.to(DEVICE)
    for seed in seeds:
        folder = ROOT / case / str(seed)
        folder.mkdir(parents=True, exist_ok=True)
        for mode, bits in [("base", None), ("control", None), ("qat4", 4), ("qat8", 8)]:
            if baseline_only and mode != "base":
                break
            path = folder / f"{mode}.pt"
            log = folder / f"{mode}.csv"
            if reuse and path.exists() and log.exists():
                restore(case, path)
                continue
            print(case, seed, mode, flush=True)
            torch.manual_seed(seed)
            model = build(case) if mode == "base" else restore(case, folder/"base.pt")
            legacy = Path(f"models/study/{seed}.pt")
            if reuse and case == "fashion-mlp" and mode == "base" and legacy.exists():
                state = torch.load(legacy, map_location="cpu", weights_only=True)
                model.load_state_dict({str(int(k[0])+1)+k[1:]: v for k, v in state.items()})
                save(model, path)
                history = pd.read_csv(f"results/study/history_{seed}.csv")
                history = history.assign(validation=history.val_accuracy*100, loss=history.train_loss)
            else:
                history = fit(model, images, labels, fit_ids, val_ids, seed, path, bits, mode != "base")
            history.to_csv(log, index=False)
