import time
import random
import pandas as pd
import numpy as np
import torch
import psutil


def accuracy(truth, predicted):
    if truth.shape != predicted.shape or truth.ndim != 1 or not truth.size:
        raise ValueError("Expected equal, nonempty prediction vectors")
    return 100 * np.mean(truth == predicted)


def agreement(reference, predicted):
    return accuracy(reference, predicted)


def classification(matrix):
    hits = matrix.diagonal()
    precision = hits / matrix.sum(0).clip(min=1)
    recall = hits / matrix.sum(1).clip(min=1)
    f1 = 2 * precision * recall / (precision + recall).clip(min=1e-15)
    return dict(precision=precision.mean(), recall=recall.mean(), macro_f1=f1.mean())


@torch.inference_mode()
def predict(model, x, size=128):
    scores = torch.cat([model(batch) for batch in x.split(size)])
    confidence, predicted = scores.float().softmax(1).max(1)
    return predicted.numpy(), confidence.numpy()


@torch.inference_mode()
def benchmark(models, x, sizes=(1, 8, 32, 64, 128, 256)):
    # Five independently shuffled rounds. Within a block all variants see the
    # same sequence of images. Calls use CPU tensors, so no CUDA work is queued.
    rng = random.Random(42)
    half = x.half()
    records = []
    for round_id in range(5):
        jobs = [(size, name) for size in sizes for name in models]
        rng.shuffle(jobs)
        for size, name in jobs:
            model, info = models[name]
            inputs = half if info["execution"] == "FP16" else x
            batches = inputs.split(size)[:len(inputs)//size]
            for i in range(10):
                model(batches[i % len(batches)])
            times = []
            for i in range(50):
                batch = batches[(50*round_id+i) % len(batches)]
                start = time.perf_counter_ns()
                model(batch)
                times.append(time.perf_counter_ns() - start)
            rss = psutil.Process().memory_info().rss
            records.extend((round_id, size, name, i, ns, rss) for i, ns in enumerate(times))
    return pd.DataFrame(records, columns=["round", "batch", "name", "call", "ns", "process_rss_bytes"])


def summarise(samples):
    groups = samples.groupby(["batch", "name"], sort=False)
    rows = []
    for (size, name), block in groups:
        ms = block.ns.to_numpy()/1e6
        baseline = groups.get_group((size, "FP32"))
        paired = baseline.groupby("round").ns.mean() / block.groupby("round").ns.mean()
        rows.append(dict(name=name, batch=size, mean_ms=ms.mean(), median_ms=np.median(ms),
                         p95_ms=np.percentile(ms, 95), images_s=1000*size/ms.mean(),
                         speedup=baseline.ns.mean()/block.ns.mean(),
                         min_speedup=paired.min(), max_speedup=paired.max(),
                         wins=int((paired > 1).sum()), process_rss_bytes=block.process_rss_bytes.max()))
    return pd.DataFrame(rows)

