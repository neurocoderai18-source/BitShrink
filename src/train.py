import time
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from .dataset import pixels, training_split
from .model import network


def train(seed=42, checkpoint="models/best.pt", log="results/training_history.csv"):
    # Vary initialisation and shuffle order, keeping validation membership fixed.
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data, fit, valid = training_split()
    x = pixels(data).to(device)
    y = data.targets.to(device)
    batches = DataLoader(fit, batch_size=128, shuffle=True)
    model = network().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.CrossEntropyLoss()
    best = -1
    history = []
    start = time.perf_counter()
    for epoch in range(1, 16):
        model.train()
        total_loss = correct = 0
        for indices in batches:
            indices = indices.to(device)
            optimizer.zero_grad()
            logits = model(x[indices])
            loss = loss_fn(logits, y[indices])
            loss.backward()
            optimizer.step()
            total_loss += loss.detach() * len(indices)
            correct += (logits.argmax(1) == y[indices]).sum()

        model.eval()
        with torch.no_grad():
            scores = model(x[valid])
            val_loss = loss_fn(scores, y[valid]).item()
            accuracy = (scores.argmax(1) == y[valid]).float().mean().item()
        if accuracy > best:
            best = accuracy
            torch.save(model.state_dict(), checkpoint)
        row = dict(epoch=epoch, train_loss=total_loss.item()/len(fit),
                   train_accuracy=correct.item()/len(fit), val_loss=val_loss,
                   val_accuracy=accuracy, seconds=time.perf_counter()-start, device=device)
        print(row, flush=True)
        history.append(row)
        pd.DataFrame(history).to_csv(log, index=False)

