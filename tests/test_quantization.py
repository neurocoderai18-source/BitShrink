import pytest
import torch
from src.model import network
from src.quantization import (calculate_scale, quantize_weights, dequantize_weights,
                              pack, unpack, encode, decode, calculate_quantization_error)


@pytest.mark.parametrize("bits", [2, 4, 8])
def test_grid(bits):
    x = torch.tensor([[-1., -.1, 0., .1, 1.]])
    q, scale = quantize_weights(x, bits)
    bound = 2**(bits-1)-1
    assert scale == 1/bound
    assert q.min() == -bound and q.max() == bound
    rebuilt = dequantize_weights(q, scale)
    assert rebuilt.shape == x.shape
    assert (x-rebuilt).abs().max() <= scale/2 + 1e-7


def test_zero():
    q, scale = quantize_weights(torch.zeros(5), 4)
    assert scale == 1 and not q.any()


@pytest.mark.parametrize("bits", [-1, 0, 1, 3, 9, 4.0])
def test_invalid(bits):
    with pytest.raises(ValueError):
        calculate_scale(torch.ones(2), bits)


@pytest.mark.parametrize("bits", [2, 4])
@pytest.mark.parametrize("length", [5, 16])
def test_packing(bits, length):
    q, _ = quantize_weights(torch.linspace(-1, 1, length).view(1, length), bits)
    storage = pack(q, bits)
    assert storage.numel() == (length*bits+7)//8
    assert torch.equal(unpack(storage, q.shape, bits), q)


def test_overflow():
    with pytest.raises(ValueError):
        pack(torch.tensor([-8], dtype=torch.int8))


def test_error():
    assert calculate_quantization_error(torch.tensor([2., 0.]), torch.zeros(2)) == (1, 2)


def test_checkpoint(tmp_path):
    torch.manual_seed(42)
    base = network()
    torch.manual_seed(42)
    assert torch.equal(network()[0].weight, base[0].weight)
    path = tmp_path / "test.pt"
    encode(base, [4, 8, 4], path)
    model = decode(path)
    assert model(torch.ones(3, 784)).shape == (3, 10)
    expected = dequantize_weights(*quantize_weights(base[0].weight, 4))
    assert torch.equal(model[0].weight, expected)

