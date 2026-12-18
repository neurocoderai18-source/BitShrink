from io import BytesIO
from itertools import product
import numpy as np
import pandas as pd
import pytest
import torch

from v2.core import CASES, build, split, grid, fake, forward, layers, save, restore
from v2.storage import convert, encode
from v2.allocator import feasible, greedy
from v2.evaluate import interval


@pytest.mark.parametrize("case", CASES)
def test_cpu_forward_and_training(case):
    model = build(case)
    shape = (1, 28, 28) if case.startswith("fashion") else (3, 32, 32)
    images = torch.rand(3, *shape)
    for bits in (4, 8):
        scores = forward(model, images, bits)
        assert scores.shape == (3, 10)
        torch.nn.functional.cross_entropy(scores, torch.arange(3)).backward()
        assert all(torch.isfinite(layer.weight.grad).all() for layer in layers(model))
        restored, _ = convert(model, [bits]*len(layers(model)))
        torch.testing.assert_close(scores, restored(images))


@pytest.mark.parametrize("n", [50000, 60000])
def test_split(n):
    fit, valid = split(n)
    assert len(fit) == n-5000 and len(valid) == 5000
    assert torch.cat([fit, valid]).unique().numel() == n
    assert not torch.isin(fit[:512], valid).any()
    assert torch.equal(split(n)[1], valid)


@pytest.mark.parametrize("shape", [(3, 3), (3, 1, 1, 3)])
def test_channel_math(shape):
    w = torch.tensor([[0., 0., 0.], [-7., 2.5, 7.], [-14., -3., 6.]]).reshape(shape)
    codes, steps = grid(w, 4, True)
    assert steps.flatten().tolist() == [1., 1., 2.]
    assert codes.flatten().tolist() == [0, 0, 0, -7, 2, 7, -7, -2, 3]
    assert grid(w, 4)[1].item() == 2.


def test_surrogate_gradient():
    w = torch.tensor([[.21, 7.]], requires_grad=True)
    out = fake(w, 4)
    assert out.tolist() == [[0., 7.]]
    out.sum().backward()
    assert torch.equal(w.grad, torch.ones_like(w))


@pytest.mark.parametrize("case", CASES)
def test_archive_metadata(case):
    model = build(case)
    widths = [4]*len(layers(model))
    blob = encode(model, widths, True)
    records = torch.load(BytesIO(blob), weights_only=True)
    for layer, (_, payload, step, bias) in zip(layers(model), records):
        assert step.nbytes == 4*layer.weight.shape[0]
        assert payload.nbytes == (layer.weight.numel()+1)//2
        assert torch.equal(bias, layer.bias)
    _, row = convert(model, widths, True)
    assert row["file_bytes"] == len(blob) > row["estimated_bytes"]
    assert row["scale_bytes"] == sum(4*l.bias.numel() for l in layers(model))
    with pytest.raises(ValueError):
        encode(model, [1]*len(widths))


def test_checkpoint_integrity(tmp_path):
    path = tmp_path/"base.pt"
    m = build("fashion-cnn")
    save(m, path)
    assert torch.equal(restore("fashion-cnn", path)[0].weight, m[0].weight)
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="checksum"):
        restore("fashion-cnn", path)


def test_greedy_interaction_and_failure():
    def measure(widths):
        losses = {(8, 8): 0, (4, 8): .1, (8, 4): .2, (4, 4): 3}
        return dict(widths=str(widths), file_bytes=sum(widths), drop_pp=losses[widths],
                    validation=90-losses[widths])
    rows = [measure(w) for w in product((4, 8), repeat=2)]
    assert greedy(2, measure, .5, 12, (4, 8)) == feasible(rows, .5, 12)
    assert greedy(2, measure, .5, 10, (4, 8)) is None
    assert greedy(2, measure, 4, 8, (4, 8))["file_bytes"] == 8


def test_interval():
    lo, hi = interval(pd.Series([-2, -1, 0, 1, 2]))
    assert hi == pytest.approx(1.963243, abs=1e-5)
    assert lo == -hi
    with pytest.raises(ValueError):
        interval(pd.Series([1]))


def test_onnx_cpu(tmp_path, monkeypatch):
    from v2.backends import export, load_engine, run
    monkeypatch.chdir(tmp_path)
    (tmp_path/"models/v2/fashion-cnn").mkdir(parents=True)
    torch.set_num_threads(1)
    model = build("fashion-cnn").eval()
    x = torch.rand(8, 1, 28, 28)
    export("fashion-cnn", model, x)
    for name in ("ORT", "ORT8"):
        session = load_engine("fashion-cnn", name)
        scores = run(name, session, x[:3].numpy())
        assert scores.shape == (3, 10) and np.isfinite(scores).all()
        if name == "ORT":
            np.testing.assert_allclose(scores, model(x[:3]).detach().numpy(), atol=1e-5)


@pytest.mark.parametrize("fault", ["scale", "codes", "bias", "reserved"])
def test_bad_archive(fault):
    from v2.storage import decode
    model = build("fashion-cnn")
    records = torch.load(BytesIO(encode(model, [8]*4, True)), weights_only=True)
    bits, codes, step, bias = records[0]
    if fault == "scale":
        step = step.double()
    if fault == "codes":
        codes = codes[:1]
    if fault == "bias":
        bias = bias.half()
    if fault == "reserved":
        codes.fill_(-128)
    records[0] = (bits, codes, step, bias)
    stream = BytesIO()
    torch.save(records, stream)
    with pytest.raises(ValueError):
        decode(model, stream.getvalue())


def test_frontier_ties():
    from v2.tables import pareto
    rows = pd.DataFrame(dict(file_bytes=[1, 1, 2, 3, 4], validation=[80, 81, 80, 81, 82]))
    assert pareto(rows).index.tolist() == [1, 4]


def test_greedy_retains_feasible_neighbours():
    def measure(widths):
        loss = {(8, 8): 0, (4, 8): .1, (8, 4): .5, (4, 4): 3}[widths]
        return dict(widths=str(widths), file_bytes=widths[0]+2*widths[1],
                    drop_pp=loss, validation=90-loss)
    rows = [measure(w) for w in product((4, 8), repeat=2)]
    # Greedy also considers all visited neighbours before giving up.
    assert greedy(2, measure, .5, 16, (4, 8)) == feasible(rows, .5, 16)


@pytest.mark.parametrize("case", CASES)
def test_published_evidence(case):
    from v2.core import SEEDS
    from v2.evaluate import summary
    from v2.tables import ROOT, read
    table = read(case, "test")
    pd.testing.assert_frame_equal(summary(table), read(case, "summary"), check_exact=False)
    with np.load(ROOT/case/"predictions.npz") as saved:
        assert len(saved["truth"]) == 10000
        for row in table.query("seed == 42").itertuples():
            assert row.accuracy == pytest.approx(100*np.mean(saved[row.variant] == saved["truth"]))
    grids = read(case, "all_grids")
    trials = read(case, "all_searches")
    assert set(grids.seed) == set(trials.seed) == set(SEEDS)
    for seed in SEEDS:
        grid = grids[grids.seed == seed]
        assert grid.widths.nunique() == len(grid) == (256 if case.endswith("cnn") else 64)
        searches = trials[trials.seed == seed]
        assert len(searches) == 10
        for row in searches.itertuples():
            allowed = grid[(grid.file_bytes <= row.budget) & (grid.drop_pp <= row.loss+1e-9)]
            if row.method == "exact":
                assert row.found == (not allowed.empty)
                if row.found:
                    assert row.file_bytes == allowed.file_bytes.min()
            if row.found:
                assert row.widths in allowed.widths.values
                assert row.gap_bytes == row.file_bytes - allowed.file_bytes.min()
    calls = read(case, "calls")
    assert len(calls) == 4800
    assert len(read(case, "runtime")) == 24
    for row in read(case, "runtime").itertuples():
        times = calls[(calls.batch == row.batch) & (calls.engine == row.engine)].ns/1e6
        assert len(times) == 200
        np.testing.assert_allclose([row.mean_ms, row.median_ms, row.p95_ms, row.images_s],
                                   [times.mean(), times.median(), times.quantile(.95), 1000*row.batch/times.mean()])
    memory = read(case, "memory")
    assert memory.groupby("engine").size().eq(3).all()
    assert (memory.peak - memory.loaded == memory.inference_delta).all()


def test_report_matches_measurements():
    from pathlib import Path
    from v2.tables import combined, comparisons, paired
    report = Path("docs/research_report.md").read_text(encoding="utf-8")
    trials = combined("all_searches")
    greedy_rows = trials[trials.method == "greedy"]
    grids = trials[trials.method == "exact"].drop_duplicates(["case", "seed"])
    assert f"{greedy_rows.gap_bytes.eq(0).sum()} of {len(greedy_rows)}" in report
    assert f"{greedy_rows.gap_bytes.max():,} bytes" in report
    assert f"{greedy_rows.seconds.sum():.2f} s" in report
    assert f"{grids.seconds.sum():.2f} s" in report
    for case in CASES:
        row = comparisons().query("case == @case and candidate == 'qat4' and reference == 'control4'").iloc[0]
        interval_text = f"[{row.low:.3f}, {row.high:.3f}]".replace("-", "−")
        assert f"+{row['mean']:.3f} | {row.sd:.3f} | {interval_text}" in report
        latency = combined("runtime").query("case == @case and batch == 128").set_index("engine")
        engines = ["Torch", "Torch8", "ORT", "ORT8"]
        assert " | ".join(f"{latency.loc[e, 'mean_ms']:.3f}" for e in engines) in report
    other = paired("cifar-cnn").drop(index=42)
    assert f"+{(other.qat4-other.control4).mean():.2f} pp" in report


def test_dashboard_offline():
    from streamlit.testing.v1 import AppTest
    app = AppTest.from_file("../app.py", default_timeout=60).run()
    pages = app.sidebar.radio[0].options
    assert len(pages) == 10
    for name in pages:
        app.sidebar.radio[0].set_value(name).run()
        assert not app.exception
        if name == "Precision optimiser":
            for case in app.selectbox[0].options:
                app.selectbox[0].set_value(case).run()
                assert not app.exception and len(app.metric) == 2
            app.multiselect[0].set_value([4, 8]).run()
            app.slider[0].set_value(0).run()
            assert len(app.warning) == 2
            app.multiselect[0].set_value([]).run()
            assert len(app.warning) == 1
        if name == "Prediction explorer":
            app.checkbox[0].check().run()
            assert not app.exception and len(app.metric) == 3
