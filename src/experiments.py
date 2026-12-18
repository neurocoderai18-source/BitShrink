import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision

from .benchmark import accuracy, agreement, classification, predict, timing
from .dataset import dataset, pixels, training_split
from .model import network
from .quantization import (calculate_compression_ratio, calculate_model_size,
                           calculate_quantization_error, decode, encode)


def weights(model):
    return [layer.weight.detach().float().flatten() for layer in model[::2]]


def convert(base, name, widths, native=False):
    path = Path("models") / (name + ".pt")
    start = time.perf_counter()
    encode(base, widths, path)
    model = decode(path, native)
    elapsed = 1000 * (time.perf_counter() - start)
    original = weights(base)
    restored = weights(decode(path) if native else model)
    mae, mse = calculate_quantization_error(torch.cat(original), torch.cat(restored))
    ideal = sum(w.numel()*bits for w, bits in zip(original, widths)) / 8
    info = dict(name=name, bits="/".join(map(str, widths)), weight_bytes=ideal,
                file_bytes=calculate_model_size(path), conversion_ms=elapsed, mae=mae, mse=mse)
    for i in range(3):
        info[f"mse_L{i+1}"] = calculate_quantization_error(original[i], restored[i])[1]
    return model, info


def compare(info, baseline, truth, pred, reference):
    size = info["file_bytes"]
    full = baseline["file_bytes"]
    score = accuracy(truth, pred)
    info.update(accuracy=score, drop_pp=accuracy(truth, reference)-score,
                agreement=agreement(reference, pred),
                ratio=calculate_compression_ratio(full, size),
                reduction_pct=100*(full-size)/full)


def sensitivity(base):
    data, fit, valid = training_split()
    pd.DataFrame({split: torch.bincount(data.targets[idx]).numpy()
                  for split, idx in [("train", fit), ("validation", valid)]},
                 index=data.classes).to_csv("results/classes.csv")
    x = pixels(data)[valid]
    truth = data.targets[valid].numpy()
    reference, _ = predict(base, x)
    _, baseline = convert(base, "FP32", [32]*3)
    rows = []
    for bits in (8, 4):
        for i, label in enumerate(["L1", "L2", "L3", "All"]):
            widths = [bits if j == i or i == 3 else 32 for j in range(3)]
            model, info = convert(base, f"I{bits}_{label}", widths)
            pred, _ = predict(model, x)
            compare(info, baseline, truth, pred, reference)
            rows.append(info)
    # Protect the layer with the largest isolated INT4 validation loss in accuracy.
    worst = max(range(3), key=lambda i: rows[4+i]["drop_pp"])
    mixed = [4]*3
    mixed[worst] = 8
    model, info = convert(base, "Mixed", mixed)
    compare(info, baseline, truth, predict(model, x)[0], reference)
    rows.append(info)
    pd.DataFrame(rows).to_csv("results/layer_sensitivity.csv", index=False)
    return mixed


def evaluate():
    torch.set_num_threads(1)
    base = network().eval()
    base.load_state_dict(torch.load("models/best.pt", map_location="cpu", weights_only=True))
    mixed = sensitivity(base)
    configs = dict(FP32=[32]*3, FP16=[16]*3, INT8=[8]*3, Native8=[8]*3,
                   INT4=[4]*3, Mixed=mixed, INT2=[2]*3)
    test = dataset(False)
    x = pixels(test)
    truth = test.targets.numpy()
    outputs = dict(truth=truth, images=test.data.numpy(), classes=test.classes)
    rows = []
    baseline_ms = {}
    for name, widths in configs.items():
        native = name == "Native8"
        inputs = x.half() if name == "FP16" else x
        execution = "dynamic INT8" if native else "FP32 reconstructed"
        if name.startswith("FP"):
            execution = name
        try:
            model, info = convert(base, name, widths, native)
            pred, confidence = predict(model, inputs)
        except (RuntimeError, NotImplementedError) as error:
            if not native and name != "FP16":
                raise
            print(name, error)
            if native:
                continue
            model = decode("models/FP16.pt").float()
            inputs = x
            execution = "FP32 reconstructed"
            pred, confidence = predict(model, inputs)
        if name == "FP32":
            baseline, reference = info, pred
        compare(info, baseline, truth, pred, reference)
        matrix = np.bincount(10*truth + pred, minlength=100).reshape(10, 10)
        outputs[name] = pred
        outputs[name+"_confidence"] = confidence
        outputs[name+"_matrix"] = matrix
        info.update(classification(matrix), execution=execution, confidence=float(confidence.mean()))
        for size in (1, 128):
            stats = timing(model, inputs, size)
            if name == "FP32":
                baseline_ms[size] = stats["mean_ms"]
            speedup = baseline_ms[size] / stats["mean_ms"]
            rows.append(dict(info, batch=size, speedup=speedup, **stats))
        print(name, info["accuracy"], flush=True)
    np.savez_compressed("models/predictions.npz", **outputs)
    table = pd.DataFrame(rows)
    table.to_csv("results/benchmark_results.csv", index=False)
    table.to_json("results/benchmark_results.json", orient="records", indent=2, double_precision=15)
    env = dict(python=platform.python_version(), os=platform.system(), torch=torch.__version__,
               torchvision=torchvision.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
               engine=torch.backends.quantized.engine, parameters=sum(p.numel() for p in base.parameters()),
               trainable=sum(p.numel() for p in base.parameters() if p.requires_grad),
               gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    Path("results/environment.json").write_text(json.dumps(env, indent=2))

