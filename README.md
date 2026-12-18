# BitShrink · Neural network compression under a byte budget

How much accuracy survives a smaller model file, and will it run faster? BitShrink measures both questions across **two architectures, two datasets and five training seeds** with PyTorch and ONNX Runtime.

On CIFAR-10, the CNN stored with INT4 weights achieved **68.462%** mean test accuracy after quantisation-aware training, compared with **55.816%** after equally many ordinary fine-tuning epochs followed by INT4 rounding. Both files were **138,879 bytes**, 7.76× smaller than the portable FP32 baseline. The gain varied from 6.48 to 23.07 percentage points across seeds.

**MLP / CNN → training and validation → packed weights or native exports → accuracy, latency and memory → dashboard**

[Research report](docs/research_report.md) · [Download PDF](docs/research_report.pdf) · [Reproduce the experiments](docs/reproduction.md) · [V1 archive](README_V1.md)

![Accuracy gains after INT4-aware training relative to matched fine-tuning and post-training rounding](figures/v2/13_summary.png)

The intervals show training-seed uncertainty on one fixed split. These four-bit files decode to FP32. For native execution, the fastest engine on this laptop was **ONNX Runtime INT8 for MLPs and ONNX Runtime FP32 for CNNs** at all six batch sizes.

## Explore the results

Python 3.12 and a local virtual environment are recommended. These commands install the CPU build on Windows. For the recorded CUDA 12.8 build use `python -m pip install -r requirements.txt` in place of the two CPU install lines.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
(Get-Content requirements.txt) -replace 'cu128','cpu' | Set-Content .venv/requirements-cpu.txt
python -m pip install -r .venv/requirements-cpu.txt
python research.py demo
streamlit run app.py
```

<details>
<summary>Linux CPU installation</summary>

```bash
python3.12 -m venv .venv
source .venv/bin/activate
sed 's/cu128/cpu/g' requirements.txt > .venv/requirements-cpu.txt
python -m pip install -r .venv/requirements-cpu.txt
python research.py demo
streamlit run app.py
```

</details>

The dashboard reads published measurements. No training, GPU or image download is required for normal use. The optional source-image toggle downloads a dataset if it is missing.

![The dashboard overview showing a paired comparison and CPU measurements](docs/images/dashboard.png)

## What survived compression?

Values are mean test accuracy in percent across five seeds. PTQ rounds the baseline after training. Channel uses one scale per output. Tuned PTQ and QAT each get three extra epochs starting at the same checkpoint. The ratio divides actual FP32 archive size by actual tensor INT4 archive size.

| Task | FP32 | INT8 PTQ | INT4 PTQ | INT4 channel | INT4 tuned PTQ | INT4 QAT | Ratio |
|---|---:|---:|---:|---:|---:|---:|---:|
| Fashion MLP | 89.004 | 88.994 | 87.972 | 88.316 | 88.352 | 89.770 | 7.84× |
| Fashion CNN | 91.408 | 91.438 | 87.494 | 90.482 | 86.830 | 91.372 | 7.69× |
| CIFAR MLP | 51.758 | 51.754 | 50.010 | 51.008 | 52.014 | 53.014 | 7.95× |
| CIFAR CNN | 68.466 | 68.448 | 60.504 | 63.604 | 55.816 | 68.462 | 7.76× |

- **Scaling** added 512 file bytes to each INT4 CNN and improved average accuracy by 2.988 and 3.100 percentage points. For INT8 the largest absolute mean change was 0.056 points.
- **Training** improved INT4 accuracy over matched PTQ in all 20 pairs. The CIFAR CNN gain averaged 12.646 points with a wide paired 95% interval of 4.113 to 21.179. The Fashion CNN interval included zero.
- **Layer sensitivity** changed with the dataset. The first convolution was most sensitive on Fashion-MNIST and the second on CIFAR-10. Protecting only the output with INT8 improved mean accuracy by 0.362–0.726 points over all-INT4.

[Paired comparisons](results/v2/comparisons.csv) · [Individual runs](results/v2) · [All figures in PNG and vector PDF](figures/v2)

## How the system works

```mermaid
flowchart TD
    A["Official training split"] --> B["Fit MLP or CNN"]
    A --> C["5,000 validation examples"]
    B --> D["Best FP32 checkpoint"]
    C --> D
    D --> E["PTQ, matched control and QAT"]
    D --> F["Greedy or exhaustive search"]
    C --> F
    F --> G["Portable weight records"]
    E --> G
    D --> H["PyTorch and ONNX exports"]
    A --> I["512 fitting examples for calibration"]
    I --> H
    G --> J["Frozen test evaluation"]
    H --> J
    H --> K["CPU timing and isolated memory"]
    J --> L["Results, report and dashboard"]
    K --> L
```

The MLP has 512 and 256 hidden units. The CNN uses 16 and 32 padded 3×3 filters, ReLU and max pooling, then a 128-unit hidden layer. Both predict ten classes. The [protocol](docs/v2_protocol.md) records the split, training schedule and exploratory additions.

For **b** bits use **m = 2^(b−1) − 1**, **s = max |W| / m** and **q = clip(round(W / s), −m, m)**. Reconstruct with **s q**. A zero group uses unit scale. A group can be one layer or one output row or filter. Four-bit records pack two signed codes into one byte after offsetting. Biases and scales remain FP32. The straight-through estimator rounds weights in the forward pass and passes the incoming gradient into floating weights during training.

## Choosing layer precision

The BitShrink Adaptive Precision Allocator minimises measured bytes under both a validation-loss limit and a file-size budget. It tests INT4, INT8, FP16 and FP32 per layer. Each greedy step scores the complete proposal and ranks reductions by accuracy cost per byte saved. Exhaustive search measures all 64 MLP or 256 CNN assignments.

![Measured results for a Fashion CNN under a half-size budget](docs/images/optimiser.png)

With five seeds and five allowed losses per case, greedy matched the smallest feasible archive in **81 of 100** decisions. All returned choices met both validation constraints. The largest miss cost **123,130 bytes**. Individual greedy queries were cheaper on average, but sharing one exhaustive grid per model and seed took 70.72 s versus 98.38 s for all separate greedy queries.

The dashboard filters measured seed-42 candidates interactively. Try the Fashion CNN at a 0.50-point allowance and half the original file size. The greedy choice uses 208,447 bytes. The exact choice uses 208,322 bytes, partly because the first FP16 layer needs no scale record. A validation constraint cannot guarantee the same test loss.

## What ran fastest?

Mean latency in milliseconds per batch of 128 on one AMD Ryzen 7 7435HS CPU thread. Five shuffled blocks each used ten warm-ups and forty recorded calls. The [raw timing files](results/v2) include 19,200 calls. Each runtime.csv includes mean, median, P95, throughput, export and load times, file length and prediction checks.

| Task | PyTorch FP32 | PyTorch dynamic INT8 | ONNX FP32 | ONNX static INT8 |
|---|---:|---:|---:|---:|
| Fashion MLP | 1.291 | 0.984 | 1.240 | **0.674** |
| Fashion CNN | 17.791 | 17.805 | **3.035** | 5.550 |
| CIFAR MLP | 4.174 | 2.456 | 3.943 | **2.026** |
| CIFAR CNN | 26.953 | 27.469 | **5.002** | 7.881 |

PyTorch dynamic INT8 converts only dense layers. The static ONNX graphs use calibrated activations and per-channel weights, including convolutions. FP32 ONNX matched every PyTorch top class. The CIFAR CNN INT8 ONNX file shrank from 1,075,995 to 278,683 bytes while accuracy fell from 69.24% to 65.88% on seed 42.

![Performance across six batch sizes](figures/v2/09_backends.png)

Three fresh processes per engine and case separated framework startup, loading and sampled inference RSS. The CIFAR CNN median incremental RSS was 25.30 MiB for float ONNX and 8.21 MiB for INT8 ONNX. The [memory measurements](figures/v2/10_memory.png) include temporary allocations and runtime overhead. The report also covers GPU allocator peaks.

## Reproduce or extend

```bash
python -m pytest -q
python research.py baseline --case fashion-cnn
python research.py allocate --case fashion-cnn --budget 300000 --loss 0.5
python research.py benchmark --case fashion-cnn
python research.py memory --case fashion-cnn
python research.py full
python research.py verify
```

Training downloads the official datasets and caches checkpoints with SHA-256 sidecars. A full run replaces V2 results and figures. Use a separate clone for a fresh replication. See the [environment and command guide](docs/reproduction.md) for CPU setup, checkpoint reuse, per-stage commands and data locations.

## Boundaries and project history

This exploratory study uses small models, one fixed split, five training seeds and one laptop. Deployment measurements and test checks of selected allocations use seed 42. Training intervals exclude dataset and hardware variation. The older Fashion-MNIST results were already known. No native INT4 runtime, universal acceleration claim or algorithmic novelty claim is made.

The [V1 README](README_V1.md), [audit](docs/audit.md), 17 original figures and earlier results remain available. Run `streamlit run v1_app.py` for that dashboard. V1 used different storage records. Its historical file lengths should stay separate from V2.

AI assistance supported implementation, experimentation, verification, visualisation and writing. This independent engineering report has not undergone peer review.

