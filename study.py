"""Repeat the accuracy and storage study independently of main.py's CPU timings."""
import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.benchmark import accuracy, predict
from src.dataset import pixels, training_split
from src.experiments import configurations, test_models, validation
from src.model import network
from src.train import train

SEEDS = (42, 123, 456, 789, 2026)
MODELS = Path("models/study")
RESULTS = Path("results/study")


@torch.no_grad()
def diagnose_int2(base):
    # Validation-only factorial comparison. Four equally spaced levels omit zero.
    data, _, valid = training_split()
    x = pixels(data)[valid]
    rows = []
    for levels in (3, 4):
        for rule in ("max", "2rms"):
            model = deepcopy(base)
            zeros = 0
            for layer in model[::2]:
                w = layer.weight.double()
                radius = w.abs().max() if rule == "max" else 2*w.square().mean().sqrt()
                if radius > 0:
                    if levels == 3:
                        w = (w/radius).round().clamp(-1, 1)*radius
                    else:
                        code = ((w/radius + 1)*1.5).round().clamp(0, 3)
                        w = (2*code-3)*radius/3
                layer.weight.copy_(w)
                zeros += (layer.weight == 0).sum().item()
            pred, _ = predict(model, x)
            rows.append(dict(levels=levels, radius=rule, zeros=zeros,
                             accuracy=accuracy(data.targets[valid].numpy(), pred)))
    return pd.DataFrame(rows)


def study(reuse):
    MODELS.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    plans = {}
    reports = {name: [] for name in ("sensitivity", "grid", "choices", "int2", "test")}
    for seed in SEEDS:
        checkpoint = MODELS / f"{seed}.pt"
        history = RESULTS / f"history_{seed}.csv"
        if not reuse or not checkpoint.exists() or not history.exists():
            train(seed, checkpoint, history)
        base = network().eval()
        base.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        folder = MODELS / str(seed)
        folder.mkdir(exist_ok=True)
        isolated, grid, selected, mixed = validation(base, folder)
        reports["sensitivity"].append(isolated.assign(seed=seed))
        reports["grid"].append(grid.assign(seed=seed))
        reports["choices"].append(selected.assign(seed=seed))
        reports["int2"].append(diagnose_int2(base).assign(seed=seed))
        # Fixed 8/4/4 is the historical comparison. Also replay the heuristic
        # and the primary validation winner across every seed.
        configs = configurations([8, 4, 4], selected)
        for widths in (mixed, [8, 4, 8]):
            if widths not in configs.values():
                configs["Grid"+"".join(map(str, widths))] = widths
        plans[seed] = base, configs, folder

    for seed, (base, configs, folder) in plans.items():
        models, _, _ = test_models(base, configs, folder)
        rows = pd.DataFrame([info for model, info in models.values()])
        reports["test"].append(rows.assign(seed=seed, change_pp=-rows.drop_pp))
    for name, frames in reports.items():
        pd.concat(frames, ignore_index=True).to_csv(RESULTS / f"{name}.csv", index=False)
    paired = pd.concat(reports["test"])
    summary = paired.groupby("name").agg(
        n=("seed", "size"), mean=("accuracy", "mean"), sd=("accuracy", "std"),
        low=("accuracy", "min"), high=("accuracy", "max"),
        change_pp=("change_pp", "mean"), sd_change=("change_pp", "std"),
        min_bytes=("file_bytes", "min"), max_bytes=("file_bytes", "max"))
    summary.to_csv(RESULTS / "summary.csv")
    plot_changes(paired)


def plot_changes(paired):
    from src.visualize import plt, NAVY, TEAL, save
    fig, ax = plt.subplots(figsize=(8, 4.4))
    names = ["FP16", "INT8", "Native8", "Grid848", "Mixed", "INT4"]
    ax.axvline(0, ls="--", color=NAVY, lw=1)
    for i, name in enumerate(names):
        changes = paired.loc[paired.name == name, "change_pp"]
        if len(changes) == len(SEEDS):
            ax.scatter(changes, i + np.linspace(-.25, .25, len(SEEDS)), color=TEAL, s=21)
    ax.set(yticks=range(len(names)), yticklabels=names,
           title="Change from each seed’s own FP32 accuracy",
           xlabel="Test accuracy change (percentage points)   /   One dot per training run")
    ax.invert_yaxis()
    ax.spines[["top", "right"]].set_visible(False)
    fig.text(.13, -.04, "Fixed 8/4/4 = Mixed. INT2 falls outside this range. See the full results table.")
    Path("figures").mkdir(exist_ok=True)
    save("17_paired_changes")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true")
    study(parser.parse_args().reuse)
