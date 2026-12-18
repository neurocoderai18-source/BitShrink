"""Compare greedy reductions with an exhaustive validation oracle."""
from itertools import product
from time import perf_counter

from .storage import WIDTHS, convert
from .core import DEVICE, layers, predict

LOSSES = (.1, .25, .5, 1., 2.)


def order(row):
    return row["file_bytes"], -row["validation"], row["widths"]


def feasible(rows, loss, budget):
    allowed = [r for r in rows if r["drop_pp"] <= loss+1e-9 and r["file_bytes"] <= budget]
    return min(allowed, key=order, default=None)


def greedy(n, measure, loss, budget, choices=WIDTHS):
    if not choices:
        raise ValueError("Select at least one precision")
    current = (max(choices),)*n
    row = measure(current)
    visited = [row]
    while True:
        options = []
        for i, old in enumerate(current):
            for bits in choices:
                if bits >= old:
                    continue
                proposal = current[:i] + (bits,) + current[i+1:]
                trial = measure(proposal)
                visited.append(trial)
                saving = row["file_bytes"] - trial["file_bytes"]
                if saving > 0 and trial["drop_pp"] <= loss+1e-9:
                    cost = (row["validation"] - trial["validation"])/saving
                    options.append((cost, -saving, proposal, trial))
        if not options:
            return feasible(visited, loss, budget)
        _, _, current, row = min(options)


def allocate(base, x, y, fraction=.5, losses=LOSSES, max_bytes=None):
    # Pass only validation tensors. Materialise each file and score its decoded weights.
    n = len(layers(base))
    x = x.to(DEVICE)
    baseline, _ = predict(base.to(DEVICE), x)
    base.cpu()
    reference = 100*(baseline == y).sum().item()/len(y)
    cache = {}

    def measure(widths):
        if widths not in cache:
            model, row = convert(base, widths)
            pred, _ = predict(model.to(DEVICE), x)
            score = 100*(pred == y).sum().item()/len(y)
            row.update(validation=score, drop_pp=reference-score)
            cache[widths] = row
        return cache[widths]

    full = measure((32,)*n)["file_bytes"]
    budget = int(full*fraction) if max_bytes is None else max_bytes
    trials = []
    for loss in losses:
        cache.clear()
        start = perf_counter()
        choice = greedy(n, measure, loss, budget)
        trials.append((loss, choice, len(cache), perf_counter()-start))
    cache.clear()
    start = perf_counter()
    grid = [measure(widths) for widths in product(WIDTHS, repeat=n)]
    optima = [feasible(grid, loss, budget) for loss in losses]
    seconds = perf_counter()-start
    results = []
    for (loss, choice, count, elapsed), optimum in zip(trials, optima):
        for method, row, calls, duration in [("greedy", choice, count, elapsed),
                                             ("exact", optimum, len(grid), seconds)]:
            record = dict(method=method, loss=loss, budget=budget, evaluated=calls,
                          seconds=duration, found=row is not None)
            if row is not None:
                record.update(row, ratio=full/row["file_bytes"],
                              gap_bytes=row["file_bytes"]-optimum["file_bytes"],
                              violation=row["drop_pp"] > loss+1e-9 or row["file_bytes"] > budget)
            results.append(record)
    return grid, results
