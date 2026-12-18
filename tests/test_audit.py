import numpy as np
import pandas as pd
import pytest
import torch

from src.benchmark import accuracy, classification, summarise
from src.model import network
from src.quantization import (calculate_quantization_error, decode, dequantize_weights,
                              encode, pack, quantize_weights, unpack)
from src.search import frontier, select


def test_manual_rounding():
    # Step = 1. Halfway cases round to even, including negatives.
    x = torch.tensor([-7., -2.5, -1.5, 0., .5, 1.5, 2.5, 7.])
    q, scale = quantize_weights(x, 4)
    assert scale == 1 and q.tolist() == [-7, -2, -2, 0, 0, 2, 2, 7]
    assert dequantize_weights(q, .25).tolist() == [-1.75, -.5, -.5, 0, 0, .5, .5, 1.75]


@pytest.mark.parametrize("bits,values,expected", [
    (4, [-3, 2, -7, 7, 0], [0x94, 0xE0, 0x07]),
    (2, [-1, 0, 1, -1, 1], [0x24, 0x02]),
])
def test_known_bytes(bits, values, expected):
    codes = torch.tensor(values, dtype=torch.int8)
    raw = torch.tensor(expected, dtype=torch.uint8)
    assert torch.equal(pack(codes, bits), raw)
    assert torch.equal(unpack(raw, codes.shape, bits), codes)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite(value):
    with pytest.raises(ValueError):
        quantize_weights(torch.tensor([value]), 4)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_extremes(bits):
    high = torch.finfo(torch.float32).max
    for value in [high, 1e-40, 0.]:
        x = torch.tensor([-value, 0., value])
        assert torch.equal(dequantize_weights(*quantize_weights(x, bits)), x)


@pytest.mark.parametrize("raw", [[255], [17], [], [7, 0]])
def test_invalid_packed_byte(raw):
    # A single INT4 code must have zero padding and cannot be 15.
    with pytest.raises(ValueError):
        unpack(torch.tensor(raw, dtype=torch.uint8), (1,), 4)


def test_invalid_inputs():
    with pytest.raises(ValueError):
        quantize_weights(torch.tensor([]), 2)
    with pytest.raises(ValueError):
        dequantize_weights(torch.ones(1), 0)
    with pytest.raises(ValueError):
        accuracy(np.ones((2, 1)), np.ones(2))
    with pytest.raises(ValueError):
        calculate_quantization_error(torch.ones(1), torch.ones(2))


@pytest.mark.parametrize("bits,payload,bias_bytes", [(32, 2140160, 3112), (16, 1070080, 1556),
                                                     (8, 535040, 3112), (4, 267520, 3112),
                                                     (2, 133760, 3112)])
def test_archive(tmp_path, bits, payload, bias_bytes):
    net = network()
    assert sum(p.numel() for p in net.parameters()) == 535818
    with torch.no_grad():
        for layer in net[::2]:
            layer.weight.zero_()
            layer.weight[0, :3] = torch.tensor([-1., 0., 1.])
    path = tmp_path / "archive.pt"
    encode(net, [bits]*3, path)
    records = torch.load(path, weights_only=True)
    assert sum(r[2].nbytes for r in records) == payload
    assert sum(r[4].nbytes for r in records) == bias_bytes
    assert path.stat().st_size > payload + bias_bytes
    restored = decode(path)
    for old, new in zip(net[::2], restored[::2]):
        assert torch.equal(new.weight.float(), old.weight)
        assert torch.equal(new.bias, old.bias.to(new.bias.dtype))


def test_truncated_archive(tmp_path):
    path = tmp_path / "bad.pt"
    torch.save([], path)
    with pytest.raises(ValueError):
        decode(path)


def test_half_overflow(tmp_path):
    model = network()
    with torch.no_grad():
        model[0].weight[0, 0] = 70000
    with pytest.raises(ValueError):
        encode(model, [16]*3, tmp_path / "huge.pt")


def test_dynamic_weights(tmp_path):
    if torch.backends.quantized.engine == "none":
        pytest.skip("No quantised backend")
    path = tmp_path / "native.pt"
    encode(network(), [8]*3, path)
    model = decode(path, native=True)
    for layer, record in zip(model[::2], torch.load(path, weights_only=True)):
        assert layer.weight().dtype == torch.qint8
        assert torch.equal(layer.weight().int_repr(), record[2])
    assert torch.isfinite(model(torch.ones(2, 784))).all()


def test_asymmetric_confusion():
    result = classification(np.array([[8, 2], [1, 9]]))
    assert result["precision"] == pytest.approx((8/9 + 9/11)/2)
    assert result["recall"] == pytest.approx(.85)
    assert result["macro_f1"] == pytest.approx((16/19 + 18/21)/2)


def test_latency_units_and_pairing():
    samples = pd.DataFrame(dict(batch=[8]*4, name=["FP32", "X"]*2, round=[0, 0, 1, 1],
                                ns=[2000000, 1000000, 4000000, 2000000], process_rss_bytes=[1]*4))
    row = summarise(samples).set_index("name").loc["X"]
    assert row.mean_ms == row.median_ms == 1.5
    assert row.p95_ms == pytest.approx(1.95)
    assert row.images_s == pytest.approx(8000/1.5)
    assert row.speedup == row.wins == 2


def test_selection_and_infeasible_budget():
    table = pd.DataFrame(dict(bits=list("abcd"), file_bytes=[2, 1, 3, 4],
                              accuracy=[88, 87, 88, 86], drop_pp=[1, 2, 1, 3]))
    assert frontier(table).pareto.tolist() == [True, True, False, False]
    assert select(table, budget=0).bits.fillna("infeasible").tolist() == [
        "infeasible", "a", "b", "infeasible"]
