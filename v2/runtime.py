"""CPU execution adapters. Import only the requested runtime in memory workers."""
from pathlib import Path

ENGINES = ("Torch", "Torch8", "ORT", "ORT8")


def artifact(case, engine):
    suffix = ".onnx" if engine.startswith("ORT") else ".pt"
    return Path("models/v2") / case / (engine + suffix)


def dynamic(model):
    import torch
    from torch import nn
    for i, layer in enumerate(model):
        if isinstance(layer, nn.Linear):
            weight = layer.weight.detach()
            step = weight.abs().max().item()/127 or 1.
            q = torch.quantize_per_tensor(weight, step, 0, torch.qint8)
            linear = torch.ao.nn.quantized.dynamic.Linear(layer.in_features, layer.out_features)
            linear.set_weight_bias(q, layer.bias.detach())
            model[i] = linear
    return model.eval()


def load_engine(case, engine, optimised=None):
    path = artifact(case, engine)
    if engine in ("ORT", "ORT8"):
        import onnxruntime as ort
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        if optimised:
            options.optimized_model_filepath = str(optimised)
        return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    import torch
    from .core import build
    model = build(case)
    if engine == "Torch8":
        model = dynamic(model)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def run(engine, model, batch):
    if engine.startswith("ORT"):
        return model.run(None, {"images": batch})[0]
    return model(batch)


def tensor_bytes(model, engine, case):
    if engine.startswith("ORT"):
        import onnx
        initializers = onnx.load(artifact(case, engine)).graph.initializer
        return sum(onnx.numpy_helper.to_array(t).nbytes for t in initializers)
    import torch
    total = 0
    for layer in model:
        if isinstance(layer, torch.ao.nn.quantized.dynamic.Linear):
            total += layer.weight().nbytes + layer.bias().nbytes
        else:
            total += sum(p.nbytes for p in layer.parameters())
    return total
