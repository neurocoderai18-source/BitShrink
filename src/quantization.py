import math
from pathlib import Path
import torch

from .model import network


def limit(bits):
    if type(bits) is not int or bits not in (2, 4, 8):
        raise ValueError("Choose 2, 4 or 8 bits")
    return 2 ** (bits - 1) - 1


def calculate_scale(weights, bits):
    bound = limit(bits)
    if weights.numel() == 0 or not weights.is_floating_point():
        raise ValueError("Expected a nonempty floating-point tensor")
    maximum = weights.double().abs().max().item()
    if not math.isfinite(maximum) or maximum > torch.finfo(torch.float32).max:
        raise ValueError("Weights must fit in finite FP32")
    if maximum and maximum / bound == 0:
        raise ValueError("Scale underflow")
    return maximum / bound if maximum else 1.0


def quantize_weights(weights, bits):
    scale = calculate_scale(weights, bits)
    bound = limit(bits)
    # Clamp before narrowing to avoid wrapping signed integers.
    codes = (weights.double() / scale).round().clamp(-bound, bound)
    return codes.to(torch.int8), scale


def dequantize_weights(codes, scale):
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Expected a finite positive scale")
    rebuilt = (codes.double() * scale).float()
    if not torch.isfinite(rebuilt).all():
        raise ValueError("Reconstruction exceeds FP32 range")
    return rebuilt


def pack(codes, bits=4):
    bound = limit(bits)
    if not codes.numel() or codes.dtype != torch.int8 or codes.min() < -bound or codes.max() > bound:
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
    shape = torch.Size(shape)
    if not shape.numel() or any(d < 0 for d in shape):
        raise ValueError("Invalid shape")
    if packed.dtype != torch.uint8 or packed.ndim != 1 or len(packed) != (shape.numel()*bits+7)//8:
        raise ValueError("Invalid packed byte vector")
    mask = 2**bits - 1
    columns = [(packed >> shift) & mask for shift in range(0, 8, bits)]
    fields = torch.stack(columns, dim=1).flatten()
    values = fields[:shape.numel()]
    if (values == mask).any() or fields[shape.numel():].any():
        raise ValueError("Reserved code or nonzero padding")
    return (values.short() - bound).to(torch.int8).reshape(shape)


def calculate_quantization_error(original, rebuilt):
    if original.shape != rebuilt.shape or not original.numel():
        raise ValueError("Expected matching nonempty tensors")
    error = original.double() - rebuilt.double()
    return error.abs().mean().item(), error.square().mean().item()


def calculate_model_size(path):
    return Path(path).stat().st_size


def calculate_compression_ratio(original, compressed):
    if not math.isfinite(original) or not math.isfinite(compressed) or min(original, compressed) <= 0:
        raise ValueError("Sizes must be positive")
    return original / compressed


def encode(model, widths, path):
    if 16 in widths and any(bits != 16 for bits in widths):
        raise ValueError("FP16 execution requires half precision throughout")
    layers = []
    for layer, bits in zip(model[::2], widths, strict=True):
        weight = layer.weight.detach()
        scale = None
        if type(bits) is not int:
            raise ValueError("Bit widths must be integers")
        if bits <= 8:
            codes, scale = quantize_weights(weight, bits)
            stored = pack(codes, bits) if bits < 8 else codes
        elif bits in (16, 32):
            stored = weight.half() if bits == 16 else weight
        else:
            raise ValueError("Unsupported precision")
        bias = layer.bias.detach()
        bias = bias.half() if bits == 16 else bias
        if not torch.isfinite(stored).all() or not torch.isfinite(bias).all():
            raise ValueError("Nonfinite parameters after conversion")
        layers.append((bits, weight.shape, stored, scale, bias))
    with open(path, "wb") as file:
        torch.save(layers, file)  # Keep internal archive names identical across variants.


def decode(path, native=False):
    model = network()
    layers = torch.load(path, weights_only=True, map_location="cpu")
    if len(layers) != 3:
        raise ValueError("Expected three linear layers")
    widths = [record[0] for record in layers]
    if (native and widths != [8]*3) or (16 in widths and widths != [16]*3):
        raise ValueError("Incompatible execution precision")
    for i, (bits, shape, stored, scale, bias) in enumerate(layers):
        layer = model[2*i]
        if type(bits) is not int or bits not in (2, 4, 8, 16, 32):
            raise ValueError("Unsupported width")
        if shape != layer.weight.shape or bias.shape != layer.bias.shape:
            raise ValueError("Archive does not match the architecture")
        dtype = torch.float16 if bits == 16 else torch.float32
        if bias.dtype != dtype or not torch.isfinite(bias).all():
            raise ValueError("Invalid bias")
        if bits == 8 and (stored.dtype != torch.int8 or (stored == -128).any()):
            raise ValueError("Invalid signed codes")
        weight = stored
        if bits <= 8:
            codes = unpack(stored, shape, bits) if bits < 8 else stored
            weight = dequantize_weights(codes, scale)
        if weight.shape != shape or weight.dtype != dtype or not torch.isfinite(weight).all():
            raise ValueError("Invalid weight tensor")
        layer.weight = torch.nn.Parameter(weight, requires_grad=False)
        layer.bias = torch.nn.Parameter(bias, requires_grad=False)
        if native:
            # Reuse our exact weight grid. PyTorch quantises activations per call.
            dynamic = torch.ao.nn.quantized.dynamic.Linear(*reversed(shape))
            dynamic.set_weight_bias(torch.quantize_per_tensor(weight, scale, 0, torch.qint8), bias)
            model[2*i] = dynamic
    return model.eval()

