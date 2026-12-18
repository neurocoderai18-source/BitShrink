# Reproducibility guide

## Environment

Use the repository root and Python 3.12. The recorded run used Windows, Python 3.12.10, PyTorch 2.9.1+cu128, torchvision 0.24.1+cu128, ONNX 1.20.1, ONNX Runtime 1.24.4, NumPy 2.5.5, pandas 3.1.2, Streamlit 1.68.0, psutil 7.2.2, matplotlib 3.11.2 and pytest 9.2.0. See [direct dependencies](../requirements.txt). No CUDA toolkit installation is required by the scripts. The CUDA wheels need a compatible driver for GPU training. CPU tests use the corresponding CPU wheels.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python research.py demo
streamlit run app.py
```

For CPU-only PowerShell setup replace the install command with these two lines.

```powershell
(Get-Content requirements.txt) -replace 'cu128','cpu' | Set-Content .venv/requirements-cpu.txt
python -m pip install -r .venv/requirements-cpu.txt
```

The demo and all dashboard tables read published results without model downloads. Optional image viewing requests local dataset pixels. Data downloads use torchvision checksums and the [Fashion-MNIST authors' mirror](https://github.com/zalandoresearch/fashion-mnist) or the [CIFAR-10 distribution](https://www.cs.toronto.edu/~kriz/cifar.html). A failed Python download retries via curl. Keep the archives and extracted files under data. Use only trusted project-generated checkpoints. The SHA-256 sidecars detect accidental changes and do not authenticate third-party files.

## Commands and outputs

| Command | Action |
|---|---|
| `python research.py baseline --case fashion-cnn` | Train or reuse one seed-42 model |
| `python research.py train` | Prepare all five baselines and three matched fine-tunes per case |
| `python research.py score` | Primary search, test scoring and per-seed summaries |
| `python research.py stability` | Repeat validation allocation for the other four seeds after scoring |
| `python research.py allocate --case fashion-cnn --budget 300000 --loss 0.5` | Run both validation searches, with budget in bytes and loss in percentage points |
| `python research.py benchmark --case fashion-cnn` | Export, verify and time seed-42 backends after baseline training |
| `python research.py memory --case fashion-cnn` | Profile previously exported backends |
| `python research.py verify` | Check local archives, predictions, primary allocations, backend hashes, raw timings and memory counts |
| `python research.py plots` | Regenerate vector PDFs, PNGs and comparison intervals from all four cases |
| `python research.py full` | Run all stages, reusing complete local training checkpoints |

Case names are fashion-mlp, fashion-cnn, cifar-mlp and cifar-cnn. The one-case full command omits combined plots. Run plots when every case is ready. Training and scoring use the GPU when available. CPU deployment runs independently. Fresh memory subprocesses make profiling slower than normal inference.

Training reuses verified checkpoints when their history files are also present. Use `python research.py full --fresh` after changing the protocol. Do not mix training outputs from different code versions. For a clean reproduction run in a separate clone. Derived V2 measurements under results/v2 and figures/v2 are replaced on rerun. Frozen V1 tables and charts remain outside these folders. V1's own main.py and study.py still write V1 outputs.

## Interpretation

The published-evidence tests check the committed report against the recorded CSV files. Local reproductions change timings and may change other outcomes. Run the tests on a clean checkout first. After generating new measurements use `python research.py verify` for local artifacts. To publish a new study update the report alongside its results.

- test.csv records paired quality and real torch.save byte lengths. The estimated payload includes FP32 bias and scale bytes. Archive overhead includes serialisation metadata and alignment. All V2 compression quality rows use decoded FP32 computation. MSE compares weights with their own unrounded source, including the corresponding fine-tuned source for QAT.
- training.csv records cumulative seconds per branch including validation and checkpoint writes. Fine-tuning uses its final epoch. Baseline selection takes the earliest validation maximum. Epoch accuracy in the curves is validation accuracy.
- summary.csv includes variants measured on all five seeds. change and change_pp mean candidate minus baseline. low and high describe the paired 95% interval. comparisons.csv adds direct paired contrasts. The direction of drop_pp in the search is reversed. Positive drop consumes accuracy allowance.
- grid.csv and search.csv are primary validation results. all_grids.csv and all_searches.csv include the four additional validation replications. Exact time and count recur across loss limits because all five decisions share one enumeration per model and seed. Failed searches have found=False and blank candidate fields. Only returned feasible candidates have a gap.
- runtime.csv covers exports from base weights. One-off conversion and loading include setup. ORT8 conversion starts from the exported float graph. CPU timing includes Python invocation and output creation, with input views ready. ORT8 uses static activation ranges and per-channel weights. Torch8 dynamically quantises dense layers only. Inspect operators in the optimised graph, retained locally. The TorchScript ONNX exporter is pinned and issues deprecation warnings in PyTorch 2.9.1.
- calls.csv contains individual timed calls. memory.csv reports byte counts. tensor_bytes counts weight and bias tensors for PyTorch and initializer arrays for ONNX. Neither includes opaque backend scratch buffers. GPU counters include input and module allocations.
- predictions.npz contains seed-42 classes, labels, predictions and confidence without raw images. Use the dashboard for inspection. SHA-256 backend hashes refer to the corresponding local export and may vary after re-export.

## V1 reference

V1 commit [d5e5d28](https://github.com/neurocoderai18-source/BitShrink/tree/d5e5d285b5c73a622fc390218a84c8f53caa6022) preserves its original scripts, dependencies, report and data tables. Its 45 tests passed before the V2 changes. The [V1 README](../README_V1.md) and `streamlit run v1_app.py` preserve access to that workflow.
