from copy import deepcopy
from time import perf_counter, perf_counter_ns
import random

import numpy as np
import onnx
import pandas as pd
import torch
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from .core import ROOT, OUT, data, split, restore, digest
from .runtime import ENGINES, artifact, dynamic, load_engine, run, tensor_bytes


class Calibration(CalibrationDataReader):
    def __init__(self, images):
        self.batches = iter(images.split(32))

    def get_next(self):
        batch = next(self.batches, None)
        return None if batch is None else {"images": batch.numpy()}


def export(case, base, calibration):
    elapsed = {}
    for engine in ENGINES:
        path = artifact(case, engine)
        start = perf_counter()
        if engine == "Torch":
            torch.save(base.state_dict(), path)
        elif engine == "Torch8":
            torch.save(dynamic(deepcopy(base)).state_dict(), path)
        elif engine == "ORT":
            torch.onnx.export(base, calibration[:1], str(path), input_names=["images"],
                              output_names=["logits"], opset_version=17, dynamo=False,
                              dynamic_axes={"images": {0: "batch"}, "logits": {0: "batch"}})
            onnx.checker.check_model(str(path))
        else:
            prepared = path.parent/"prepared.onnx"
            quant_pre_process(str(artifact(case, "ORT")), str(prepared))
            quantize_static(str(prepared), str(path), Calibration(calibration),
                            quant_format=QuantFormat.QDQ, per_channel=True,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8)
            onnx.checker.check_model(str(path))
        elapsed[engine] = 1000*(perf_counter()-start)
    return elapsed


def time_calls(models, images):
    rng = random.Random(42)
    records = []
    for block in range(5):
        jobs = [(e, b) for e in ENGINES for b in (1, 8, 32, 64, 128, 256)]
        rng.shuffle(jobs)
        for engine, size in jobs:
            model = models[engine]
            batches = images.split(size)[:len(images)//size]
            if engine.startswith("ORT"):
                batches = [b.numpy() for b in batches]
            for i in range(10):
                run(engine, model, batches[i % len(batches)])
            for i in range(40):
                batch = batches[(block*40+i) % len(batches)]
                start = perf_counter_ns()
                run(engine, model, batch)
                records.append((engine, size, block, i, perf_counter_ns()-start))
    return pd.DataFrame(records, columns=["engine", "batch", "block", "call", "ns"])


def benchmark(case):
    torch.set_num_threads(1)
    out = OUT / case
    out.mkdir(parents=True, exist_ok=True)
    base = restore(case, ROOT/case/"42/base.pt")
    x, y, _ = data(case)
    train, _ = split(len(y))
    conversion = export(case, base, x[train[:512]])
    images, labels, _ = data(case, False)
    models, rows = {}, []
    for engine in ENGINES:
        path = artifact(case, engine)
        start = perf_counter()
        model = load_engine(case, engine)
        load_ms = 1000*(perf_counter()-start)
        models[engine] = model
        operators = ""
        if engine.startswith("ORT"):
            optimised = path.with_suffix(".opt.onnx")
            load_engine(case, engine, optimised)
            operators = " ".join(sorted({node.op_type for node in onnx.load(optimised).graph.node}))
        with torch.inference_mode():
            inputs = [b.numpy() if engine.startswith("ORT") else b for b in images.split(128)]
            logits = np.concatenate([np.asarray(run(engine, model, b)) for b in inputs])
            if engine == "Torch":
                reference = np.concatenate([base(b).numpy() for b in inputs])
                np.testing.assert_array_equal(logits, reference)
            if engine == "Torch8":
                source = dynamic(deepcopy(base))
                np.testing.assert_array_equal(logits, np.concatenate([source(b).numpy() for b in inputs]))
            if engine == "ORT":
                np.testing.assert_allclose(logits, reference, atol=.001, rtol=.001)
                ort_source = logits
            source_scores = ort_source if engine == "ORT8" else reference
            pred = logits.argmax(1)
            rows.append(dict(engine=engine, file_bytes=path.stat().st_size, sha256=digest(path),
                             tensor_bytes=tensor_bytes(model, engine, case), operators=operators,
                             conversion_ms=conversion[engine], load_ms=load_ms,
                             accuracy=100*np.mean(pred == labels.numpy()),
                             agreement=100*np.mean(pred == reference.argmax(1)),
                             source_agreement=100*np.mean(pred == source_scores.argmax(1)),
                             max_logit_error=np.abs(logits-source_scores).max()))
    with torch.inference_mode():
        calls = time_calls(models, images)
    calls.to_csv(out/"calls.csv", index=False)
    stats = []
    for (engine, size), group in calls.groupby(["engine", "batch"]):
        ms = group.ns.to_numpy()/1e6
        baseline = calls[(calls.engine == "Torch") & (calls.batch == size)]
        stats.append(dict(engine=engine, batch=size, mean_ms=ms.mean(), median_ms=np.median(ms),
                          p95_ms=np.percentile(ms, 95), images_s=1000*size/ms.mean(),
                          speedup=baseline.ns.mean()/group.ns.mean()))
    pd.DataFrame(rows).merge(pd.DataFrame(stats), on="engine").to_csv(out/"runtime.csv", index=False)
