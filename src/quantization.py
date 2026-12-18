from pathlib import Path
import torch

from .model import network


def limit(bits):
    if type(bits) is not int or bits not in (2, 4, 8):
        raise ValueError("Choose 2, 4 or 8 bits")
    return 2 ** (bits - 1) - 1


def calculate_scale(weights, bits):
    maximum = weights.double().abs().max().item()
    bound = limit(bits)
    if not torch.isfinite(weights).all():
        raise ValueError("Expected finite weights")
    return maximum / bound if maximum else 1.0


def quantize_weights(weights, bits):
    scale = calculate_scale(weights, bits)
    bound = limit(bits)
    # Clamp before narrowing to avoid wrapping signed integers.
    codes = (weights.double() / scale).round().clamp(-bound, bound)
    return codes.to(torch.int8), scale


def dequantize_weights(codes, scale):
    return (codes.double() * scale).float()


def pack(codes, bits=4):
    bound = limit(bits)
    if codes.dtype != torch.int8 or codes.min() < -bound or codes.max() > bound:
        raise ValueError("Expected symmetric signed codes")
    count = 8 // bits
    # Offset to unsigned values and pad only the final incomplete byte.
    values = (codes.flatten() + bound).byte()
    rows = torch.nn.functional.pad(values, (0, -values.numel() % count)).view(-1, count)
    packed = torch.zeros_like(rows[:, 0])
    for column in range(count):
        packed |= rows[:, column] << (column * bits)
    return packed


def unpack(packed, shape, bits=4):
    bound = limit(bits)
    mask = 2**bits - 1
    columns = [(packed >> shift) & mask for shift in range(0, 8, bits)]
    values = torch.stack(columns, dim=1).flatten()[:shape.numel()]
    return (values.short() - bound).to(torch.int8).reshape(shape)


def calculate_quantization_error(original, rebuilt):
    error = original.double() - rebuilt.double()
    return error.abs().mean().item(), error.square().mean().item()


def calculate_model_size(path):
    return Path(path).stat().st_size


def calculate_compression_ratio(original, compressed):
    if compressed <= 0 or original <= 0:
        raise ValueError("Sizes must be positive")
    return original / compressed


def encode(model, widths, path):
    layers = []
    for layer, bits in zip(model[::2], widths, strict=True):
        weight = layer.weight.detach()
        scale = None
        if bits <= 8:
            codes, scale = quantize_weights(weight, bits)
            stored = pack(codes, bits) if bits < 8 else codes
        elif bits in (16, 32):
            stored = weight.half() if bits == 16 else weight
        else:
            raise ValueError("Unsupported precision")
        bias = layer.bias.detach()
        layers.append((bits, weight.shape, stored, scale, bias.half() if bits == 16 else bias))
    with open(path, "wb") as file:
        torch.save(layers, file)  # Keep internal archive names identical across variants.


def decode(path, native=False):
    model = network()
    layers = torch.load(path, weights_only=True, map_location="cpu")
    for i, (bits, shape, stored, scale, bias) in enumerate(layers):
        layer = model[2*i]
        weight = stored
        if bits <= 8:
            codes = unpack(stored, shape, bits) if bits < 8 else stored
            weight = dequantize_weights(codes, scale)
        layer.weight.data = weight
        layer.bias.data = bias
        if native:
            # Reuse our exact weight grid. PyTorch quantises activations per call.
            dynamic = torch.ao.nn.quantized.dynamic.Linear(*reversed(shape))
            dynamic.set_weight_bias(torch.quantize_per_tensor(weight, scale, 0, torch.qint8), bias)
            model[2*i] = dynamic
    return model.eval()

