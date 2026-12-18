"""Fresh-process memory probes. No framework imports before choosing the engine."""
import json
from pathlib import Path
import subprocess
import sys
import threading

import numpy as np
import psutil

from .runtime import ENGINES, load_engine, run


def worker(case, engine):
    process = psutil.Process()
    gpu = engine == "CUDA"
    inputs = np.load(Path("models/v2")/case/"batch.npy")
    if engine.startswith("ORT"):
        import onnxruntime
    else:
        import torch
        from .core import build
        torch.set_num_threads(1)
        torch.set_grad_enabled(False)
        inputs = torch.from_numpy(inputs)
        if gpu:
            inputs = inputs.cuda()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
    before = process.memory_info().rss
    model = load_engine(case, "Torch" if gpu else engine)
    if gpu:
        model.cuda()
        torch.cuda.synchronize()
    loaded = process.memory_info().rss
    samples = [loaded]
    done = threading.Event()

    def sample():
        while not done.wait(.001):
            samples.append(process.memory_info().rss)

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        for _ in range(40):
            run(engine, model, inputs)
            if gpu:
                torch.cuda.synchronize()
            samples.append(process.memory_info().rss)
    finally:
        done.set()
        thread.join()
    row = dict(engine=engine, baseline=before, loaded=loaded, loaded_delta=loaded-before,
               peak=max(samples), inference_delta=max(samples)-loaded,
               lifetime_peak=getattr(process.memory_info(), "peak_wset", None))
    if gpu:
        row.update(allocated=torch.cuda.memory_allocated(), reserved=torch.cuda.memory_reserved(),
                   peak_allocated=torch.cuda.max_memory_allocated(),
                   peak_reserved=torch.cuda.max_memory_reserved())
    return row


def profile(case):
    import pandas as pd
    import torch
    from .core import data, OUT, ROOT
    x, _, _ = data(case, False)
    np.save(ROOT/case/"batch.npy", x[:128].numpy())
    engines = list(ENGINES)
    if torch.cuda.is_available():
        engines.append("CUDA")
    rows = []
    for repeat in range(3):
        for engine in engines:
            command = [sys.executable, "-m", "v2.memory", case, engine]
            row = json.loads(subprocess.check_output(command, text=True))
            rows.append(dict(row, repeat=repeat))
    pd.DataFrame(rows).to_csv(OUT/case/"memory.csv", index=False)


if __name__ == "__main__":
    print(json.dumps(worker(*sys.argv[1:])))
