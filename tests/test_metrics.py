import numpy as np
import pytest
from src.benchmark import accuracy, agreement, classification
from src.quantization import calculate_compression_ratio


def test_sizes():
    assert calculate_compression_ratio(100, 25) == 4
    with pytest.raises(ValueError):
        calculate_compression_ratio(1, 0)


def test_predictions():
    a = np.array([1, 2, 3, 4])
    b = np.array([1, 2, 4, 3])
    assert accuracy(a, b) == agreement(b, a) == 50


def test_macro():
    result = classification(np.array([[2, 0], [2, 0]]))
    assert result["precision"] == .25
    assert result["recall"] == .5
    assert result["macro_f1"] == pytest.approx(1/3)

