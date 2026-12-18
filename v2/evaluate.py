"""Score frozen models and pair each measurement to its seed's own baseline."""
import numpy as np
import pandas as pd

from .core import DEVICE, OUT, ROOT, SEEDS, data, layers, predict, restore, split
from .allocator import allocate
from .storage import convert


def variants(n):
    yield "FP32", "base", [32]*n, False
    yield "FP16", "base", [16]*n, False
    for bits in (8, 4):
        for channel in (False, True):
            label = "channel" if channel else "tensor"
            yield f"{label}{bits}", "base", [bits]*n, channel
        yield f"qat{bits}", f"qat{bits}", [bits]*n, False
        yield f"control{bits}", "control", [bits]*n, False
    yield "control", "control", [32]*n, False
    yield "ends8", "base", [8]+[4]*(n-2)+[8], False
    yield "output8", "base", [4]*(n-1)+[8], False
    for i in range(n):
        widths = [32]*n
        widths[i] = 4
        yield f"layer{i+1}", "base", widths, False


def interval(values):
    # Two-sided Student t, df = 4. Summaries require all five paired runs.
    if len(values) != 5:
        raise ValueError("Expected all five seeds")
    half = 2.776445105*values.std(ddof=1)/np.sqrt(5)
    return values.mean()-half, values.mean()+half


def summary(table):
    records = []
    for name, rows in table.groupby("variant"):
        if set(rows.seed) != set(SEEDS):
            continue
        low, high = interval(rows.change_pp)
        records.append(dict(variant=name, mean=rows.accuracy.mean(), sd=rows.accuracy.std(),
                            change=rows.change_pp.mean(), paired_sd=rows.change_pp.std(),
                            low=low, high=high, file_bytes=rows.file_bytes.mean(),
                            ratio=rows.ratio.mean(), agreement=rows.agreement.mean(), mse=rows.mse.mean()))
    return pd.DataFrame(records)


def stability(case):
    """Replicate the primary search on other seeds, using only validation data."""
    x, y, _ = data(case)
    _, valid = split(len(y))
    out = OUT/case
    grids = [pd.read_csv(out/"grid.csv").assign(seed=42)]
    searches = [pd.read_csv(out/"search.csv").assign(seed=42)]
    for seed in SEEDS[1:]:
        base = restore(case, ROOT/case/str(seed)/"base.pt")
        grid, search = allocate(base, x[valid], y[valid])
        grids.append(pd.DataFrame(grid).assign(seed=seed))
        searches.append(pd.DataFrame(search).assign(seed=seed))
    pd.concat(grids).to_csv(out/"all_grids.csv", index=False)
    pd.concat(searches).to_csv(out/"all_searches.csv", index=False)


def evaluate(case, fraction=.5, losses=None):
    folder = ROOT / case
    out = OUT / case
    out.mkdir(parents=True, exist_ok=True)
    x, y, _ = data(case)
    _, valid = split(len(y))
    val_x, val_y = x[valid], y[valid]
    del x, y
    primary = restore(case, folder/"42/base.pt")
    options = {} if losses is None else {"losses": losses}
    grid, selected = allocate(primary, val_x, val_y, fraction, **options)
    pd.DataFrame(grid).to_csv(out/"grid.csv", index=False)
    pd.DataFrame(selected).to_csv(out/"search.csv", index=False)
    plans = list(variants(len(layers(primary))))
    extra = sorted({row["widths"] for row in selected if row["found"]})
    # Selection is complete before reading the test split.
    test, truth, classes = data(case, False)
    test = test.to(DEVICE)
    val_x = val_x.to(DEVICE)
    saved = dict(truth=truth.numpy(), classes=np.array(classes))
    rows, curves = [], []
    for seed in SEEDS:
        run = folder / str(seed)
        models = {}
        for mode in ("base", "control", "qat4", "qat8"):
            models[mode] = restore(case, run/f"{mode}.pt")
            history = pd.read_csv(run/f"{mode}.csv")
            curves.append(history[["epoch", "loss", "validation", "seconds", "device"]].assign(seed=seed, mode=mode))
        assignments = plans.copy()
        if seed == 42:
            for widths in extra:
                assignments.append(("selected-"+widths, "base", list(map(int, widths.split("/"))), False))
        for name, mode, widths, channel in assignments:
            model, row = convert(models[mode], widths, channel)
            model.to(DEVICE)
            pred, confidence = predict(model, test)
            val_pred, _ = predict(model, val_x)
            score = 100*(pred == truth).sum().item()/len(truth)
            if name == "FP32":
                baseline, reference, full = score, pred, row["file_bytes"]
            row.update(seed=seed, variant=name, accuracy=score, change_pp=score-baseline,
                       validation=100*(val_pred == val_y).sum().item()/len(val_y),
                       agreement=100*(pred == reference).sum().item()/len(truth),
                       ratio=full/row["file_bytes"])
            rows.append(row)
            if seed == 42:
                saved[name] = pred.numpy().astype("uint8")
                saved[name+"_confidence"] = confidence.numpy()
        print(case, seed, "evaluated", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(out/"test.csv", index=False)
    summary(table).to_csv(out/"summary.csv", index=False)
    pd.concat(curves).to_csv(out/"training.csv", index=False)
    np.savez_compressed(out/"predictions.npz", **saved)
