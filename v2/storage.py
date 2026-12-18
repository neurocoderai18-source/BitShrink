"""Portable weight records. All variants decode into FP32 operations."""
from copy import deepcopy
from io import BytesIO
import torch

from src.quantization import pack, unpack
from .core import grid, layers

WIDTHS = (4, 8, 16, 32)


def encode(model, widths, channel=False):
    records = []
    for layer, bits in zip(layers(model), widths, strict=True):
        if type(bits) is not int or bits not in WIDTHS:
            raise ValueError("Unsupported precision")
        w = layer.weight.detach().cpu()
        bias = layer.bias.detach().cpu()
        step = None
        if bits < 16:
            codes, step = grid(w, bits, channel)
            codes = codes.to(torch.int8)
            payload = pack(codes) if bits == 4 else codes
        else:
            payload = w.half() if bits == 16 else w
        if not torch.isfinite(w).all() or not torch.isfinite(bias).all():
            raise ValueError("Expected finite weights and biases")
        if not torch.isfinite(payload).all() or (step is not None and not (step > 0).all()):
            raise ValueError("Cannot represent weights")
        records.append((bits, payload, step, bias))
    stream = BytesIO()
    torch.save(records, stream)
    return stream.getvalue()


def decode(base, blob):
    model = deepcopy(base).cpu().eval()
    records = torch.load(BytesIO(blob), weights_only=True, map_location="cpu")
    scales = payload = 0
    for layer, record in zip(layers(model), records, strict=True):
        bits, stored, step, bias = record
        payload += stored.nbytes + bias.nbytes
        if type(bits) is not int or bits not in WIDTHS or bias.dtype != torch.float32:
            raise ValueError("Invalid record type")
        if bias.shape != layer.bias.shape or not torch.isfinite(bias).all():
            raise ValueError("Invalid archive")
        if bits < 16:
            channel_shape = (layer.weight.size(0),) + (1,)*(layer.weight.ndim-1)
            if not isinstance(step, torch.Tensor) or step.dtype != torch.float32:
                raise ValueError("Invalid scale type")
            if step.shape not in (channel_shape, (1,)*layer.weight.ndim):
                raise ValueError("Invalid scale axes")
            codes = unpack(stored, layer.weight.shape) if bits == 4 else stored
            if codes.shape != layer.weight.shape or codes.dtype != torch.int8:
                raise ValueError("Invalid code tensor")
            if (codes == -128).any() or not (step > 0).all():
                raise ValueError("Invalid grid")
            scales += step.nbytes
            weight = codes.float()*step
        else:
            if step is not None or stored.dtype != (torch.float16 if bits == 16 else torch.float32):
                raise ValueError("Invalid floating format")
            weight = stored.float()
        if weight.shape != layer.weight.shape or not torch.isfinite(weight).all():
            raise ValueError("Invalid weight")
        with torch.no_grad():
            layer.weight.copy_(weight)
            layer.bias.copy_(bias)
    return model, scales, payload


def convert(base, widths, channel=False):
    blob = encode(base, widths, channel)
    model, scales, payload = decode(base, blob)
    errors = [(a.weight.detach()-b.weight.detach()).flatten() for a, b in zip(layers(base), layers(model))]
    mse = torch.cat(errors).double().square().mean().item()
    return model, dict(widths="/".join(map(str, widths)), file_bytes=len(blob),
                       scale_bytes=scales, estimated_bytes=payload+scales,
                       overhead_bytes=len(blob)-payload-scales, mse=mse)
