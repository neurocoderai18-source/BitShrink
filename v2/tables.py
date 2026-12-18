"""Small tables derived only from saved measurements. No model imports."""
from pathlib import Path
import pandas as pd
import numpy as np

CASES = ["fashion-mlp", "fashion-cnn", "cifar-mlp", "cifar-cnn"]
LABELS = ["Fashion MLP", "Fashion CNN", "CIFAR MLP", "CIFAR CNN"]
ROOT = Path("results/v2")


def read(case, table):
    return pd.read_csv(ROOT/case/f"{table}.csv")


def combined(table):
    return pd.concat([read(case, table).assign(case=case) for case in CASES], ignore_index=True)


def paired(case):
    scores = read(case, "test").pivot(index="seed", columns="variant", values="accuracy")
    return scores


def comparisons():
    rows = []
    for case in CASES:
        scores = paired(case)
        tests = read(case, "test").groupby("variant").mean(numeric_only=True)
        pairs = [("output8", "tensor4"), ("ends8", "tensor4")]
        for bits in ("4", "8"):
            pairs.extend([("channel"+bits, "tensor"+bits), ("qat"+bits, "tensor"+bits),
                          ("qat"+bits, "control"+bits), ("qat"+bits, "control")])
        for a, b in pairs:
            delta = scores[a]-scores[b]
            if delta.count() != 5:
                raise ValueError("Missing seed")
            half = 2.776445105*delta.std()/np.sqrt(5)
            rows.append(dict(case=case, candidate=a, reference=b, mean=delta.mean(),
                             sd=delta.std(), low=delta.mean()-half, high=delta.mean()+half,
                             wins=int((delta > 0).sum()),
                             extra_bytes=tests.loc[a, "file_bytes"]-tests.loc[b, "file_bytes"]))
    return pd.DataFrame(rows)


def pareto(grid):
    ordered = grid.sort_values(["file_bytes", "validation"], ascending=[True, False])
    return ordered[ordered.validation > ordered.validation.cummax().shift(fill_value=-1)]
