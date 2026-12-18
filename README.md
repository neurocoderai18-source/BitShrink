# BitShrink — Neural Network Compression and Quantisation

**How much precision does a neural network actually need?**

BitShrink measures how much disk space a Fashion-MNIST classifier can save before its predictions change. It converts one trained PyTorch checkpoint into seven inference configurations and measures CPU latency separately from storage.

![BitShrink INT8 summary](figures/14_executive_summary.png)

## Results on 10,000 held-out images

| Model | File MB | Compression | Accuracy | Agreement | Batch 1 ms | Batch 128 ms |
|---|---:|---:|---:|---:|---:|---:|
| FP32 | 2.146 | 1.00× | 88.90% | 100.00% | 0.0745 | 1.2781 |
| FP16 | 1.074 | 2.00× | 88.89% | 99.99% | 0.1736 | 17.8891 |
| INT8 | 0.541 | 3.97× | 88.93% | 99.61% | 0.0700 | 1.2314 |
| Native8 | 0.541 | 3.97× | 88.93% | 99.48% | 0.3489 | 0.9343 |
| INT4 | 0.273 | 7.86× | 87.60% | 94.52% | 0.0748 | 1.2160 |
| Mixed | 0.474 | 4.53× | 88.27% | 96.11% | 0.0729 | 1.2334 |
| INT2 | 0.139 | 15.39× | 11.24% | 11.10% | 0.0693 | 1.2238 |

Times are mean milliseconds per forward call on one AMD Ryzen 7 7435HS CPU thread. File sizes use decimal MB. Accuracy and agreement come from batch-128 evaluation. Speed ratios above one indicate faster inference at that batch size.

**INT8 gave the smallest file that matched or exceeded FP32 accuracy in this run.** The difference was three additional correct predictions. Manual INT8 changed 39 predictions and Native8 changed 52. This small accuracy gap offers little evidence of a general improvement. INT2 saved the most space but accuracy fell to 11.24%.

**Batch size changed the runtime result.** Native8 took 4.68× as long as FP32 for one image but ran 1.37× faster for 128 images, reaching 137,007 images/s. FP16 was slower at both sizes. Small timing differences among reconstructed variants reflect repeat measurements of FP32 execution.

![File size and test accuracy](figures/06_compression_vs_accuracy.png)

## Model and training

Fashion-MNIST contains 28 × 28 grayscale images in ten clothing categories. The [class counts](results/classes.csv) cover the seeded training and validation split. Each original training class has 6,000 examples. Each pixel is divided by 255.

```mermaid
flowchart LR
  A["784 pixels"] --> B["Linear 512"]
  B --> C["ReLU"]
  C --> D["Linear 256"]
  D --> E["ReLU"]
  E --> F["10 logits"]
```

All 535,818 parameters were trainable. Adam used a learning rate of 0.001 and batches of 128 with cross entropy. Seed 42 assigned 55,000 examples to training and 5,000 to validation. The RTX 4050 Laptop GPU completed 15 epochs in 14.25 seconds. Epoch 15 achieved the highest validation accuracy, 89.20%. Training accuracy was 92.94%, with training and validation losses of 0.1852 and 0.3303. All conversions start from that checkpoint.

![Training curves](figures/02_training_curves.png)

## How weights are stored and executed

A smaller file can help distribute a model to a device with limited storage. Whether it also helps inference depends on what the device actually executes. For each weight matrix $W$ and bit width $b$, the manual symmetric quantiser uses

$$m=2^{b-1}-1,\quad s=\frac{\max |W|}{m}$$

$$Q=\mathrm{clip}(\mathrm{round}(W/s),-m,m),\qquad \hat W=sQ.$$

An all-zero matrix uses a scale of one. INT4 packs two codes per byte and INT2 packs four. Integer formats keep FP32 biases. The reported file ratio divides the FP32 archive length by each candidate's archive length including metadata.

- **FP16** stores half weights and biases and uses half inputs on CPU.
- **INT8, INT4, INT2 and Mixed** reconstruct FP32 weights once before inference. They simulate the prediction effects of reduced weight precision.
- **Native8** uses the same INT8 storage grid with PyTorch dynamic quantised CPU linear operations. Activations are quantised at runtime.

![CPU timings](figures/05_inference_latency.png)

## Which layer needs more bits?

On validation data, converting only the first layer to INT4 cost **1.38 percentage points**, versus 0.18 for the second layer and 0.96 for the output. Isolated INT8 changes were all within 0.06 points. Before test evaluation, the largest isolated INT4 drop selected **8/4/4** bits in network order. The first layer holds about 75% of the weights, so protecting it is expensive.

![Validation sensitivity](figures/10_layer_sensitivity.png)

Mixed recovered 0.67 percentage points over INT4 on the test set. It saved another 66,816 bytes relative to INT8 while losing 0.66 points. Uniform INT4 remains the smaller option if a 1.30-point loss from FP32 is acceptable.

![Uniform and mixed precision](figures/11_mixed_precision_comparison.png)

## Reproduce locally

The tested environment used Windows, Python 3.12.10, PyTorch 2.9.1 with CUDA 12.8 and torchvision 0.24.1. The GPU had 6,141 MiB of VRAM and the machine had 24 GB of RAM. The pinned wheels target CUDA 12.8. For CPU-only installation replace cu128 with cpu throughout requirements.txt. Training automatically uses CPU when CUDA is unavailable.

```powershell
git clone https://github.com/neurocoderai18-source/BitShrink.git
cd BitShrink
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m pytest -q
python main.py
python main.py --reuse
streamlit run app.py
```

Run the full command once to download the dataset and generate local checkpoints and predictions. The optional `--reuse` command repeats evaluation and replaces measurements using the existing checkpoint. The app reads the latest saved results. Choose a precision, filter disagreements and vary the quantisation grid with the calculator.

## Evidence and limitations

The [benchmark CSV](results/benchmark_results.csv) and [JSON](results/benchmark_results.json) include mean, median and P95 times from 500 calls after 30 warm-ups, throughput, conversion overhead, process RSS, confidence, macro metrics and weight errors. Data loading and model conversion are outside timed calls. RSS includes the entire process. Reconstructed weights occupy FP32 memory. A single seed and laptop cannot establish universal speedups. Future work could compare per-channel scales, repeat training across seeds and profile native INT4 kernels on supported devices.

| Location | Contents |
|---|---|
| [src](src) | Dataset, model, training, quantisation, benchmarking and plotting |
| [tests](tests) | Mathematical and checkpoint checks |
| [results](results) | Training history, validation experiments, environment and test metrics |
| [figures](figures) | Fourteen figures including examples and confusion matrices |
| [docs](docs) | [Mathematics](docs/mathematics.md), [protocol](docs/methodology.md) and [limitations](docs/limitations.md) |
| `data/`, `models/` | Local downloads, archives and predictions excluded from Git |

## References and disclosure

- [Xiao, Rasul and Vollgraf, Fashion-MNIST](https://github.com/zalandoresearch/fashion-mnist)
- [PyTorch](https://pytorch.org/) and [torchvision](https://github.com/pytorch/vision)
- [Kingma and Ba, Adam](https://arxiv.org/abs/1412.6980)

OpenAI Codex assisted with implementation, execution, testing, visualisation and documentation. The measurements come from local runs.

