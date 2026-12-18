# BitShrink — Neural Network Compression and Quantisation

**How much precision does a neural network actually need?**

On Fashion-MNIST, storing weights as INT8 cut the file by **74.80%**. Across five training seeds, the mean test accuracy change after reconstruction was **−0.010 percentage points**. Running dynamic INT8 on this laptop became faster than FP32 only at larger batch sizes.

![Native INT8 versus FP32 on one CPU thread](figures/15_batch_speedup.png)

## When does native INT8 help?

On an AMD Ryzen 7 7435HS with one PyTorch thread and the oneDNN quantised backend, single-image dynamic INT8 took **4.02× as long** as FP32. At batch 128 it delivered **1.33×** FP32 throughput, about 138,280 images/s. These are forward calls with inputs ready on CPU.

| Batch | 1 | 8 | 32 | 64 | 128 | 256 |
|---|---:|---:|---:|---:|---:|---:|
| FP32 time / Native8 time | 0.25× | 0.43× | 0.75× | 0.98× | 1.33× | 1.44× |
| Native8 wins in five rounds | 0 | 0 | 0 | 0 | 5 | 5 |

[Follow-up measurements](results/probe.csv) put the transition near **64–72 images**. Batch 64 won one of five follow-up rounds. Batch 72 was the first tested size that won all five, by a small margin. Dynamic activation quantisation and dispatch could impose fixed costs that larger batches absorb. No operator profiling was performed to isolate the cause.

## What changes across training runs?

We trained five classifiers with identical split membership. Each row compares a representation with its own seed's FP32 checkpoint. Accuracy is the percentage correct on the same 10,000 test images at batch 128. SD is the sample standard deviation across training seeds. Δ is candidate minus FP32 in percentage points.

| Representation | Portable bytes | Ratio | Mean accuracy ± SD (%) | Mean Δ (pp) | Range (%) |
|---|---:|---:|---:|---:|---:|
| FP32 | 2,145,813 | 1.00× | 89.004 ± 0.274 | 0 | 88.73–89.46 |
| FP16 | 1,074,197 | 2.00× | 88.998 ± 0.267 | −0.006 | 88.73–89.44 |
| INT8 reconstructed | 540,693 | 3.97× | 88.994 ± 0.245 | −0.010 | 88.78–89.41 |
| Native8 dynamic | 540,693 | 3.97× | 88.970 ± 0.262 | −0.034 | 88.70–89.40 |
| INT4 | 273,173 | 7.86× | 87.972 ± 0.466 | −1.032 | 87.50–88.48 |
| 8/4/4 | 473,877 | 4.53× | 88.440 ± 0.411 | −0.564 | 87.95–88.93 |
| **8/4/8** | **475,221** | **4.52×** | **88.864 ± 0.283** | **−0.140** | **88.57–89.31** |
| INT2 | 139,413 | 15.39× | 10.656 ± 0.920 | −78.348 | 10.00–12.00 |

![Paired changes in accuracy](figures/17_paired_changes.png)

The [original run](results/original) gained three correct predictions with manual INT8. Across seeds its paired changes were +0.03, −0.02, −0.05, −0.06 and +0.05 pp. These observations do not establish an accuracy improvement or formal equivalence. The [per-seed table](results/study/test.csv) includes extra variants selected on individual seeds. Only configurations tested on all five appear above.

## Which layers deserve eight bits?

There are eight possible assignments of four or eight bits to three weight matrices. The [validation search](results/grid.csv) compares all eight. A point lies on the frontier when no other configuration is at least as accurate and at least as small with one strict advantage.

![Validation accuracy versus file size](figures/16_pareto.png)

| Seed 42 validation rule | Widths in layer order | Validation accuracy | Test accuracy |
|---|---|---:|---:|
| Smallest within 0.5 pp of FP32 | 8/4/8 | 88.84% | 88.86% |
| Smallest within 1 pp | 8/4/4 | 88.26% | 88.27% |
| Smallest within 2 pp | 4/4/4 | 87.36% | 87.60% |
| Highest accuracy within 500,000 bytes | 8/4/8 | 88.84% | 88.86% |

The budget winner was **8/4/8 in all five runs**. Giving the output layer eight bits cost just 1,344 additional file bytes compared with 8/4/4 and recovered 0.424 pp on average. The first layer was most sensitive to isolated INT4 in three runs and the output layer in two. [All selections](results/study/choices.csv) used validation data. The test set was already seen in the original project, so the extension is exploratory.

## What actually runs?

Each weight matrix uses one symmetric grid with nearest-even rounding. For bit width $b$,

$$m=2^{b-1}-1,\qquad s=\max |W|/m,\qquad Q=\mathrm{clip}(\mathrm{round}(W/s),-m,m),\qquad \hat W=sQ.$$

Zero matrices use a scale of one. Packed INT4 stores two codes per byte, INT2 four. Integer archives keep FP32 biases. File sizes include metadata.

- **FP16** uses half tensors on this CPU. Internal accumulation precision depends on the backend.
- **INT8, INT4, INT2 and mixed widths** reconstruct FP32 weights before timing. Their small files do not imply small runtime buffers or faster arithmetic.
- **Native8** uses PyTorch dynamic INT8 linear operations. Its portable archive is byte-identical to INT8. Its separately saved dynamic state dictionary measured **542,719 bytes**. Backend working memory is separate.
- **INT2** uses three symmetric levels. At seed 42, 534,642 of 535,040 weights became zero. A [validation-only diagnostic](results/study/int2.csv) shows that changing the range and the number of levels both matter.

## Model and training

Fashion-MNIST has ten clothing categories. Each image becomes 784 grayscale values scaled to [0, 1]. The [split](results/classes.csv) uses 55,000 training and 5,000 validation examples. The network has 535,818 trainable parameters.

```mermaid
flowchart LR
  A["784 pixels"] --> B["Linear 512"] --> C["ReLU"] --> D["Linear 256"] --> E["ReLU"] --> F["10 logits"]
```

Adam used a learning rate of 0.001, cross entropy and batches of 128 for 15 epochs. Training ran on an RTX 4050 Laptop GPU. The first checkpoint with maximum validation accuracy wins.

![Seed 42 training curves](figures/02_training_curves.png)

## Reproduce locally

Tested on Windows with Python 3.12.10 and CUDA 12.8 wheels. For CPU-only installation replace `cu128` with `cpu` throughout requirements.txt. Timing depends on hardware and machine load.

```powershell
git clone https://github.com/neurocoderai18-source/BitShrink.git
cd BitShrink
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python main.py
python study.py
streamlit run v1_app.py
```

- `python main.py` trains seed 42, selects widths, evaluates test predictions, benchmarks six batch sizes and creates the app inputs and figures 1–16.
- `python study.py` runs the five-seed comparison and figure 17. It keeps separate checkpoints. Both commands accept `--reuse` to skip completed training and replace derived results. Run from the project root.
- The app compares stored predictions, disagreement cases, confidence, timing and validation choices. Its calculator exposes rounding and reconstruction error.

## Evidence and limits

| Location | Purpose |
|---|---|
| [Audit](docs/audit.md) | Original claims, independent checks, corrections and evidence limits |
| [Protocol](docs/methodology.md), [math](docs/mathematics.md), [limitations](docs/limitations.md) | Formulas, timing and interpretation |
| [CPU results](results/benchmark_results.csv), [raw calls](results/timings.csv), [batch effects](results/native_batches.csv) | Latency, throughput, confidence, errors, memory and agreement |
| [Five-seed study](results/study), [figures](figures) | Histories, sensitivity, validation choices and plots |
| [Source](src), [tests](tests) | Training, storage format, evaluation and checks |

One dataset, one split and one CPU limit generalisation. Process RSS includes all loaded models and other allocations. A useful next experiment would measure isolated peak memory and compare per-channel scales on new data. Raw images, checkpoints and individual predictions remain local.

## References and development

- [Fashion-MNIST by Xiao, Rasul and Vollgraf](https://github.com/zalandoresearch/fashion-mnist)
- [PyTorch](https://pytorch.org/) and [torchvision](https://github.com/pytorch/vision)
- [Adam by Kingma and Ba](https://arxiv.org/abs/1412.6980)

OpenAI Codex assisted with implementation, experimental execution, audit, testing, visualisation and writing. Results were measured locally. The audit was an additional AI-assisted review of the same project.
