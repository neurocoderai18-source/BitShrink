"""Cross-check local artifacts against persisted V2 measurements."""
import numpy as np
import torch
from .core import ROOT, DEVICE, data, digest, restore, predict
from .storage import encode, decode
from .tables import ROOT as RESULTS, read
from .runtime import artifact


def verify(case):
    run = ROOT/case/"42"
    table = read(case, "test")
    x, truth, _ = data(case, False)
    saved = np.load(RESULTS/case/"predictions.npz")
    np.testing.assert_array_equal(saved["truth"], truth.numpy())
    for row in table[table.seed == 42].itertuples():
        name = row.variant
        mode = "control" if name.startswith("control") else name if name.startswith("qat") else "base"
        base = restore(case, run/f"{mode}.pt")
        widths = list(map(int, row.widths.split("/")))
        blob = encode(base, widths, name.startswith("channel"))
        np.testing.assert_equal(len(blob), row.file_bytes)
        archive = run/(name.replace("/", "-")+".weights")
        archive.write_bytes(blob)
        model, _, _ = decode(base, archive.read_bytes())
        pred, _ = predict(model.to(DEVICE), x)
        np.testing.assert_array_equal(saved[name], pred.numpy())
        np.testing.assert_allclose(row.accuracy, 100*np.mean(saved[name] == saved["truth"]))

    grid = read(case, "grid")
    search = read(case, "search")
    for trial in search.itertuples():
        allowed = grid[(grid.drop_pp <= trial.loss+1e-9) & (grid.file_bytes <= trial.budget)]
        if trial.method == "exact":
            np.testing.assert_equal(trial.found, not allowed.empty)
            if trial.found:
                np.testing.assert_equal(trial.file_bytes, allowed.file_bytes.min())
        if trial.found:
            np.testing.assert_equal(trial.widths in allowed.widths.values, True)
            np.testing.assert_equal(trial.gap_bytes, trial.file_bytes-allowed.file_bytes.min())

    calls = read(case, "calls")
    for row in read(case, "runtime").itertuples():
        path = artifact(case, row.engine)
        np.testing.assert_equal(digest(path), row.sha256)
        times = calls[(calls.engine == row.engine) & (calls.batch == row.batch)].ns/1e6
        np.testing.assert_equal(len(times), 200)
        np.testing.assert_allclose([row.mean_ms, row.median_ms, row.p95_ms, row.images_s],
                                   [times.mean(), times.median(), times.quantile(.95), 1000*row.batch/times.mean()])
    memory = read(case, "memory")
    np.testing.assert_equal(memory.groupby("engine").size().eq(3).all(), True)
    print(case, "verified")
