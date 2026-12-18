import time
import numpy as np
import torch
import psutil


def accuracy(truth, predicted):
    return 100 * np.mean(truth == predicted)


def agreement(reference, predicted):
    return 100 * np.mean(reference == predicted)


def classification(matrix):
    hits = matrix.diagonal()
    precision = hits / matrix.sum(0).clip(min=1)
    recall = hits / matrix.sum(1).clip(min=1)
    f1 = 2 * precision * recall / (precision + recall).clip(min=1e-15)
    return dict(precision=precision.mean(), recall=recall.mean(), macro_f1=f1.mean())


@torch.inference_mode()
def predict(model, x):
    scores = torch.cat([model(batch) for batch in x.split(128)])
    confidence, predicted = scores.float().softmax(1).max(1)
    return predicted.numpy(), confidence.numpy()


@torch.inference_mode()
def timing(model, x, size):
    # CPU only. Prepare views before the clock starts.
    batches = x.split(size)[:len(x)//size]
    for i in range(30):
        model(batches[i % len(batches)])
    times = []
    for i in range(500):
        batch = batches[i % len(batches)]
        start = time.perf_counter_ns()
        model(batch)
        times.append((time.perf_counter_ns() - start) / 1e6)
    return dict(mean_ms=np.mean(times), median_ms=np.median(times),
                p95_ms=np.percentile(times, 95), images_s=1000*size/np.mean(times),
                process_rss_bytes=psutil.Process().memory_info().rss)

