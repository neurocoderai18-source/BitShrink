import json
from itertools import product
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision

from .benchmark import accuracy, agreement, classification, predict, benchmark, summarise
from .dataset import dataset, pixels, training_split
from .model import network
from .search import frontier, select
from .quantization import (calculate_compression_ratio, calculate_model_size,
                           calculate_quantization_error, decode, encode)


def weights(model):
    return [layer.weight.detach().float().flatten() for layer in model[::2]]


def convert(base, name, widths, native=False, folder="models"):
    path = Path(folder) / (name + ".pt")
    start = time.perf_counter()
    encode(base, widths, path)
    model = decode(path, native)
    elapsed = 1000 * (time.perf_counter() - start)
    original = weights(base)
    if native:
        restored = [layer.weight().dequantize().flatten() for layer in model[::2]]
    else:
        restored = weights(model)
    mae, mse = calculate_quantization_error(torch.cat(original), torch.cat(restored))
    ideal = sum(w.numel()*bits for w, bits in zip(original, widths)) / 8
    info = dict(name=name, bits="/".join(map(str, widths)), weight_bytes=ideal,
                file_bytes=calculate_model_size(path), conversion_ms=elapsed, mae=mae, mse=mse)
    bias_bytes = sum(layer.bias.numel() for layer in base[::2]) * (2 if widths[0] == 16 else 4)
    info.update(bias_bytes=bias_bytes, overhead_bytes=info["file_bytes"]-ideal-bias_bytes)
    if native:
        state_path = Path(folder) / "dynamic_state.pt"
        with state_path.open("wb") as file:
            torch.save(model.state_dict(), file)
        info["native_state_bytes"] = calculate_model_size(state_path)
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


def validation(base, folder):
    data, _, valid = training_split()
    x = pixels(data)[valid]
    truth = data.targets[valid].numpy()
    reference, _ = predict(base, x)
    _, baseline = convert(base, "FP32", [32]*3, folder=folder)

    def assess(name, widths):
        model, info = convert(base, name, widths, folder=folder)
        pred, _ = predict(model, x)
        compare(info, baseline, truth, pred, reference)
        return info

    isolated = []
    for bits in (8, 4):
        for i, label in enumerate(["L1", "L2", "L3", "All"]):
            widths = [bits if j == i or i == 3 else 32 for j in range(3)]
            isolated.append(assess(f"I{bits}_{label}", widths))
    worst = max(range(3), key=lambda i: isolated[4+i]["drop_pp"])
    mixed = [4]*3
    mixed[worst] = 8
    isolated.append(assess("Mixed", mixed))
    combinations = [assess("Grid"+"".join(map(str, widths)), widths)
                    for widths in product((4, 8), repeat=3)]
    grid = frontier(pd.DataFrame(combinations))
    return pd.DataFrame(isolated), grid, select(grid), mixed


def configurations(mixed, selected):
    configs = dict(FP32=[32]*3, FP16=[16]*3, INT8=[8]*3, Native8=[8]*3,
                   INT4=[4]*3, Mixed=mixed, INT2=[2]*3)
    for bits in selected.bits.dropna().unique():
        widths = list(map(int, bits.split("/")))
        if widths not in configs.values():
            configs["Grid"+bits.replace("/", "")] = widths
    return configs


def test_models(base, configs, folder):
    test = dataset(False)
    x = pixels(test)
    truth = test.targets.numpy()
    outputs = dict(truth=truth, images=test.data.numpy(), classes=test.classes)
    models = {}
    for name, widths in configs.items():
        native = name == "Native8"
        if native and torch.backends.quantized.engine == "none":
            print("Skipping Native8 because there is no quantised engine")
            continue
        try:
            model, info = convert(base, name, widths, native, folder)
        except NotImplementedError as error:
            if not native:
                raise
            print("Skipping unsupported Native8", error)
            continue
        inputs = x.half() if name == "FP16" else x
        execution = "dynamic INT8" if native else "FP32 reconstructed"
        if name.startswith("FP"):
            execution = name
        try:
            pred, confidence = predict(model, inputs)
        except (RuntimeError, NotImplementedError) as error:
            message = str(error).lower()
            if not any(term in message for term in ("not implemented", "unsupported", "could not run")):
                raise
            if native:
                print("Skipping unsupported Native8", error)
                continue
            if name != "FP16":
                raise
            model = model.float()
            execution = "FP32 reconstructed"
            pred, confidence = predict(model, x)
        if name == "FP32":
            baseline, reference = info, pred
        compare(info, baseline, truth, pred, reference)
        matrix = np.bincount(10*truth + pred, minlength=100).reshape(10, 10)
        outputs[name] = pred
        outputs[name+"_confidence"] = confidence
        outputs[name+"_matrix"] = matrix
        info.update(classification(matrix), execution=execution, confidence=float(confidence.mean()))
        models[name] = model, info
        print(name, info["accuracy"], flush=True)
    return models, outputs, x


def probe_crossover(models, x):
    pair = {name: models[name] for name in ("FP32", "Native8")}
    samples = benchmark(pair, x, sizes=(32, 64, 72, 80, 88, 96, 112, 128))
    samples.to_csv("results/probe_timings.csv", index=False)
    summarise(samples).sort_values("batch").to_csv("results/probe.csv", index=False)


def evaluate():
    torch.set_num_threads(1)
    base = network().eval()
    base.load_state_dict(torch.load("models/best.pt", map_location="cpu", weights_only=True))
    data, fit, valid = training_split()
    pd.DataFrame({split: torch.bincount(data.targets[idx]).numpy()
                  for split, idx in [("train", fit), ("validation", valid)]},
                 index=data.classes).to_csv("results/classes.csv")
    isolated, grid, selected, mixed = validation(base, "models")
    isolated.to_csv("results/layer_sensitivity.csv", index=False)
    grid.to_csv("results/grid.csv", index=False)
    selected.to_csv("results/choices.csv", index=False)
    models, outputs, x = test_models(base, configurations(mixed, selected), "models")
    np.savez_compressed("models/predictions.npz", **outputs)
    samples = benchmark(models, x)
    samples.to_csv("results/timings.csv", index=False)
    quality = pd.DataFrame([info for model, info in models.values()])
    table = quality.merge(summarise(samples), on="name").sort_values("batch", kind="stable")
    # Keep the common batch-128 quality comparison separate from batch effects.
    if "Native8" in models:
        probe_crossover(models, x)
        native = models["Native8"][0]
        scores = []
        for size in sorted(table.batch.unique()):
            pred, _ = predict(native, x, int(size))
            scores.append(dict(batch=size, accuracy=accuracy(outputs["truth"], pred),
                               agreement_with_native128=agreement(outputs["Native8"], pred)))
        pd.DataFrame(scores).to_csv("results/native_batches.csv", index=False)
    table.to_csv("results/benchmark_results.csv", index=False)
    table.to_json("results/benchmark_results.json", orient="records", indent=2, double_precision=15)
    env = dict(python=platform.python_version(), os=platform.system(), torch=torch.__version__,
               torchvision=torchvision.__version__, cuda=torch.version.cuda, threads=torch.get_num_threads(),
               engine=torch.backends.quantized.engine, parameters=sum(p.numel() for p in base.parameters()),
               trainable=sum(p.numel() for p in base.parameters() if p.requires_grad),
               gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None)
    Path("results/environment.json").write_text(json.dumps(env, indent=2))

