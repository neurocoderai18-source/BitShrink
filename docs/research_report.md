# BitShrink

## An empirical study of mixed-precision neural network compression under accuracy and storage constraints

**Independent technical report · Version 2 · December 2026**

### Abstract

How much test accuracy can a small classifier retain when each weight has only four bits? We trained two architectures on two datasets and compared three interventions at a fixed weight width. We changed the scale granularity, adjusted precision by layer and fine-tuned with simulated quantisation. Each accuracy comparison paired the same five training seeds. We then asked whether the resulting storage gains translated to faster execution in separate CPU deployment experiments.

On the CIFAR-10 CNN, four-bit-aware training reached 68.462% mean test accuracy against 55.816% after the same number of floating-point fine-tuning epochs followed by rounding. The paired gain was 12.646 percentage points with a wide 95% interval of 4.113 to 21.179. Greedy allocation matched the smallest feasible file in 81 of 100 validation decisions. On one laptop CPU, ONNX Runtime INT8 won the MLP timings and ONNX Runtime FP32 won the CNN timings at all six measured batch sizes.

![Effect of training with rounded weights](../figures/v2/13_summary.png)

*Figure 1. Mean test accuracy differences between two equal-epoch training branches. Each bar spans a descriptive 95% interval across five paired seeds. All four-bit files decode to FP32 before inference.*

---

## 01   Research questions and context

### Introduction

Reducing precision changes several costs. A small download can expand into full-sized floating-point tensors. Conversely, an efficient CPU kernel can require format conversion, calibration and temporary buffers. BitShrink measures these costs separately to help a developer choose what to store and what to run.

### Questions

1. When does the accuracy gain from a separate scale for each output justify the extra bytes?
2. Can three epochs with rounded weights recover more accuracy than ordinary fine-tuning followed by rounding?
3. Do convolutional layers or classifier outputs consistently need more precision? Does a fixed policy transfer between tasks?
4. How close does a greedy allocator come to the smallest feasible archive? What does it cost to search?
5. Which deployed backend wins at a given batch size, and how does process memory compare with file size?

### Related work

Jacob et al. [3] describe quantisation with training and integer-arithmetic inference. We isolate a simpler intervention, rounding weights during the forward pass and leaving activations floating point. Our gradient approximation follows the straight-through idea discussed by Bengio et al. [4]. A rounded forward pass gives no evidence of accelerated execution.

Wang et al. [5] study mixed precision using hardware feedback. Our much smaller experiments permit complete enumeration. We use measured file length as the objective and validation accuracy as a constraint. This makes the cost of a greedy mistake observable and limits the conclusions to this search space. We make no claim of algorithmic priority.

### Scope of evidence

The V1 Fashion-MNIST test results were already known. We recorded the [primary protocol](v2_protocol.md) before scoring the extensions. After the Fashion runs, we added an exploratory output-only policy and replicated the validation search across additional seeds. No test labels enter either allocation algorithm. The study is exploratory and has no institutional endorsement or peer review.

---

## 02   Data and training design

### Fixed data roles

Fashion-MNIST [1] contains greyscale clothing images. CIFAR-10 [2] contains colour images of objects and animals. Each has ten classes. We divided pixel values by 255 and used no augmentation. A seed-42 permutation of the official training split held back its last 5,000 examples. Every model on a dataset used the same membership.

| Dataset | Input C × H × W | Fit | Validation | Test |
|---|---|---:|---:|---:|
| Fashion-MNIST | 1 × 28 × 28 | 55,000 | 5,000 | 10,000 |
| CIFAR-10 | 3 × 32 × 32 | 45,000 | 5,000 | 10,000 |

The first 512 fitting indices supplied ONNX calibration ranges. Validation controlled baseline checkpoint selection and precision allocation. The original test split supplied the reported classification scores.

### Network architectures

| Architecture | Fashion parameters | CIFAR parameters |
|---|---:|---:|
| MLP | 535,818 | 1,707,274 |
| CNN | 206,922 | 268,650 |

The MLP flattens the input and applies dense layers of widths 512, 256 and 10. ReLU follows each hidden layer. The CNN uses two padded 3 × 3 convolutions with 16 and 32 outputs. Each has ReLU and 2 × 2 max pooling. The resulting 32 feature maps flatten into 1,568 or 2,048 values. A 128-unit ReLU layer feeds ten outputs. Parameter counts include biases.

### Matched training

Training seeds were 42, 123, 456, 789 and 2026. Each baseline used cross entropy, Adam at 0.001, batches of 128 and 15 epochs. We kept the earliest validation maximum. The five Fashion MLP baselines reuse V1 checkpoints with layer indices shifted for the explicit flatten operation.

Each baseline supplied the starting weights for three branches. Ordinary FP32, INT4-aware and INT8-aware training each used a fresh Adam optimiser at 0.0001 and identical shuffled index orders for three epochs. We kept the final epoch, then quantised the ordinary branch at both widths to control for additional training. Equal epochs can have different wall times.

---

## 03   Representations and estimators

### Symmetric integer weights

For width b, set **m = 2^(b−1) − 1**. For one group of weights W use **s = max |W| / m**. An all-zero group gets s = 1. Compute **q = clip(round(W / s), −m, m)** using ties to even, then reconstruct **W′ = s q**. INT4 uses codes −7 through 7. With a peak of 0.70 the step is 0.10, so −0.26 maps to −3 and reconstructs as −0.30.

A group is either a full weight tensor or one output row or filter. The channel rule takes the maximum over every axis except the first. An output count C adds 4(C − 1) scale bytes per layer. Biases stay FP32. The FP16 variant casts only weights to half precision.

### What is measured

- **Portable size** equals the length of the serialised record. The estimate adds packed codes or floating weights, biases and scales. INT4 offsets each code by seven and packs two fields per byte. Container metadata and alignment explain the remaining bytes.
- **Compression ratio** divides the same model’s FP32 archive bytes by candidate bytes. Runtime exports use their own formats and sizes.
- **Weight MSE** averages squared differences over all individual weights against the corresponding unrounded checkpoint. This gives larger layers greater influence.
- **Agreement** counts matching top predictions with the original FP32 model, including shared errors. Accuracy instead measures matches to ground truth.

### Straight-through training

Let R round and reconstruct, and let D detach a value from gradient tracking. The forward weight is **R(D(w)) + (w − D(w))**. The parenthesis contributes zero to the prediction but passes the incoming gradient into w. Adam updates floating weights. This biased derivative approximation lets the model adapt to the discretised forward pass.

The portable experiments evaluate decoded FP32 tensors throughout. Neither the straight-through calculation nor bit packing measures native INT4 arithmetic. Section 09 uses separate deployment exports.

---

## 04   What does a separate scale buy?

Mean test accuracies below use five seeds. Tensor and channel columns represent post-training quantisation (PTQ) at four or eight bits. FP32 includes the sample standard deviation. Changes in this report use percentage points (pp).

| Task | FP32 (%) | Tensor 4 | Channel 4 | Tensor 8 | Channel 8 |
|---|---:|---:|---:|---:|---:|
| Fashion MLP | 89.004 ± 0.274 | 87.972 | 88.316 | 88.994 | 88.974 |
| Fashion CNN | 91.408 ± 0.179 | 87.494 | 90.482 | 91.438 | 91.410 |
| CIFAR MLP | 51.758 ± 0.244 | 50.010 | 51.008 | 51.754 | 51.756 |
| CIFAR CNN | 68.466 ± 0.591 | 60.504 | 63.604 | 68.448 | 68.504 |

### Four-bit storage and fidelity

Each pair reads from tensor to channel. MSE values below are multiplied by 10,000 for readability. File sizes include overhead.

| Task | File bytes | FP32 ratio | MSE × 10⁴ | Agreement (%) |
|---|---:|---:|---:|---:|
| Fashion MLP | 273,801 → 276,745 | 7.84 → 7.75 | 10.38 → 2.22 | 94.69 → 96.60 |
| Fashion CNN | 108,031 → 108,543 | 7.69 → 7.65 | 9.20 → 2.07 | 91.60 → 96.39 |
| CIFAR MLP | 859,529 → 862,473 | 7.95 → 7.92 | 1.96 → 0.25 | 82.95 → 88.60 |
| CIFAR CNN | 138,879 → 139,391 | 7.76 → 7.73 | 4.48 → 1.30 | 72.92 → 80.85 |

MLP scale payloads grew from 12 to 3,112 bytes. CNN scales grew from 16 to 744 bytes. Alignment and metadata changed too, leaving actual increases of 2,944 and 512 bytes respectively.

### Decision under a tight budget

At INT4 the CNNs gained 2.988 and 3.100 pp on average for just 512 bytes. The MLP gains were 0.344 and 0.998 pp. Channel scaling reduced MSE and raised average agreement in all four cases. It improved accuracy in 18 of 20 paired runs. The largest increases were also variable, so check validation before paying for extra scales.

At INT8 mean channel effects ranged from −0.028 to +0.056 pp. All four paired intervals included zero. These runs give little accuracy-based reason to prefer the larger INT8 records.

---

## 05   Sensitivity and transfer

### One change at a time

We converted one layer to tensor INT4 with all other weights at FP32. The entries are mean changes against each architecture’s own baseline. Layer order follows the forward pass. The first two CNN layers are convolutional. The last layer of each architecture predicts the ten logits.

| Task | Layer 1 | Layer 2 | Layer 3 | Layer 4 |
|---|---:|---:|---:|---:|
| Fashion MLP | −0.622 | −0.156 | −0.438 | — |
| Fashion CNN | −2.316 | −0.186 | −0.526 | −0.262 |
| CIFAR MLP | −0.052 | −1.006 | −0.484 | — |
| CIFAR CNN | −3.104 | −3.884 | −0.652 | −0.764 |

The most sensitive single layer was convolutional in both CNNs. Its position changed with the dataset. The second Fashion convolution was less sensitive than either dense layer. The largest MLP layer by storage had little individual effect on CIFAR. Parameter count alone is a poor guide to allocation here.

![Output precision and model sensitivity](../figures/v2/05_transfer.png)

*Figure 2. Mean test accuracy change from FP32. The middle policy raises only the output to INT8. The last raises both ends.*

Output protection improved means by 0.362–0.726 pp at a cost of 640 bytes for CNNs and 1,344 for MLPs. Protecting both ends improved CNN means by 3.010 and 3.214 pp over uniform INT4 for 704 and 832 extra bytes. The same policy costs the CIFAR MLP 787,776 extra bytes for 0.760 pp. Its first dense matrix dominates the file.

---

## 06   What did training add?

The main comparison holds training epochs, batches, starting checkpoint and final archive size fixed. **Tuned PTQ** trains in FP32 for three additional epochs and rounds at the end. **QAT** applies the straight-through rule throughout those epochs. Columns below are mean test accuracy in percent.

| Task | Tuned FP32 | Tuned PTQ4 | QAT4 | Tuned PTQ8 | QAT8 |
|---|---:|---:|---:|---:|---:|
| Fashion MLP | 90.002 | 88.352 | 89.770 | 89.966 | 89.994 |
| Fashion CNN | 91.922 | 86.830 | 91.372 | 91.944 | 91.882 |
| CIFAR MLP | 53.610 | 52.014 | 53.014 | 53.536 | 53.650 |
| CIFAR CNN | 69.434 | 55.816 | 68.462 | 69.376 | 69.426 |

![Three additional epochs](../figures/v2/03_epochs.png)

*Figure 3. Average validation accuracy. Epoch zero uses the baseline or its corresponding rounded form. Each panel has its own vertical scale.*

Against original PTQ, QAT4 recovered 1.798, 3.878, 3.004 and 7.958 pp respectively. Against tuned floating weights it still lost 0.232–0.972 pp. INT8-aware gains against matched PTQ were much smaller, from −0.062 to +0.114 pp. The CIFAR CNN’s mean weight MSE rose from 0.000448 for initial PTQ4 to 0.000460 for QAT4, relative to each branch’s own source. A good classifier can tolerate substantial rounding error.

Mean three-epoch wall times in table order were 2.66, 3.61, 2.07 and 2.59 seconds for FP32, 3.98, 5.37, 3.14 and 4.15 for QAT4, and 3.94, 5.65, 3.06 and 4.08 for QAT8. Timings include validation and checkpoint writes on the local GPU training setup.

---

## 07   Uncertainty across training runs

For each seed compute **d = accuracy(candidate) − accuracy(reference)**. Report the sample mean and sample standard deviation of the five differences. The two-sided 95% Student interval uses **mean(d) ± 2.776 × SD(d) / √5**, with four degrees of freedom. Pairing removes variation shared by the two branches of each starting model.

| QAT4 minus tuned PTQ4 | Mean (pp) | Paired SD | 95% interval (pp) |
|---|---:|---:|---:|
| Fashion MLP | +1.418 | 0.725 | [0.517, 2.319] |
| Fashion CNN | +4.542 | 3.983 | [−0.404, 9.488] |
| CIFAR MLP | +1.000 | 0.301 | [0.626, 1.374] |
| CIFAR CNN | +12.646 | 6.872 | [4.113, 21.179] |

### Inspect the largest effect

| CIFAR CNN seed | FP32 | PTQ4 | Tuned PTQ4 | QAT4 | Paired gain |
|---|---:|---:|---:|---:|---:|
| 42 | 69.24 | 56.82 | 45.25 | 68.32 | +23.07 |
| 123 | 68.83 | 64.34 | 62.16 | 68.64 | +6.48 |
| 456 | 67.93 | 60.38 | 57.70 | 68.05 | +10.35 |
| 789 | 67.85 | 60.66 | 52.90 | 68.75 | +15.85 |
| 2026 | 68.48 | 60.32 | 61.07 | 68.55 | +7.48 |

The largest gap partly reflects an unusually poor tuned PTQ result for seed 42. Every seed still favoured QAT4. The paired mean for the other four seeds is +10.04 pp. This sensitivity check leaves the primary estimate unchanged.

### What the intervals cover

The calculation assumes independent training runs and approximately normal paired differences. Five observations give little ability to check either assumption. The same examples, split and laptop recur. Intervals describe training variation conditional on those choices. They exclude uncertainty from new inputs, new datasets and new devices. No multiplicity correction was applied. Read the intervals as descriptive evidence. Individual results and [direct contrasts](../results/v2/comparisons.csv) accompany the report.

---

## 08   BitShrink Adaptive Precision Allocator

For each layer choose INT4, INT8, FP16 or FP32. Minimise **measured file bytes** subject to a maximum of half the original archive and a validation loss limit of 0.10, 0.25, 0.50, 1 or 2 pp. Break equal sizes by higher validation accuracy, then by the width string. The search uses tensor scales and original checkpoints.

Greedy starts at FP32 and measures every single-layer reduction from its current configuration. Discard moves that exceed the loss limit or save no bytes. Follow the smallest incremental accuracy loss per saved byte. Re-evaluate the whole network after each proposed change to capture interactions. Intermediate states may exceed the byte budget. Return the best feasible candidate visited, or report failure.

Exhaustive search checks all 4³ = 64 MLP or 4⁴ = 256 CNN assignments. Both methods use actual serialisation and 5,000 validation images per candidate. The table covers five limits on five seeds per task. A match means equal minimum bytes.

| Task | Matches | Mean trials per greedy query | Greedy seconds | Full grid seconds |
|---|---:|---:|---:|---:|
| Fashion MLP | 24 / 25 | 28.80 | 0.53 | 1.19 |
| Fashion CNN | 10 / 25 | 50.12 | 0.78 | 4.04 |
| CIFAR MLP | 25 / 25 | 29.16 | 1.48 | 3.47 |
| CIFAR CNN | 22 / 25 | 53.48 | 1.13 | 5.45 |

**All 200 returned decisions satisfied both validation constraints.** Greedy matched the minimum in 81 of 100 comparisons. For CIFAR CNN seed 456 at 0.25 pp, greedy chose 8/8/8/8 with a 0.14 pp drop and 273,087 bytes. Exact chose 8/16/4/32 with a 0.24 pp drop and 149,957 bytes. That saves 123,130 bytes and increases compression from 3.95× to 7.19×.

### Which search should a developer run?

Greedy averaged fewer trials and less time for a single request. Across all requests its separate caches required 4,039 evaluations and 98.38 s. Reusing each full grid for five limits required 3,200 evaluations and 70.72 s. For these small models and repeated queries, enumerate once. Sharing a greedy cache could change that comparison.

Only seed 42 selected files received test checks. On the CIFAR MLP, 4/8/8 met the 0.50 pp allowance with 0.38 pp validation loss but lost 0.53 pp on test. Validation feasibility carries no guarantee for new examples.

---

## 09   Deployment on one CPU thread

We reloaded four seed-42 exports. **Torch** and **ORT** execute FP32 in PyTorch and ONNX Runtime. **Torch8** uses native dynamic INT8 dense layers and floating CNN convolutions. **ORT8** uses static calibration, unsigned 8-bit activations and signed per-channel weights [6]. Its optimised graphs contained QGemm and, for CNNs, QLinearConv. Backends therefore differ in precision coverage and implementation.

Each AMD Ryzen 7 7435HS CPU run used one inference thread, ready inputs and five shuffled blocks. Each engine and batch combination received ten warm-ups and forty timed forward calls per block. The 19,200 measured calls include invocation and output creation. Throughput equals batch size divided by mean latency in seconds. The table gives milliseconds per batch of 128.

| Task | Torch | Torch8 | ORT | ORT8 | Fastest images/s |
|---|---:|---:|---:|---:|---:|
| Fashion MLP | 1.291 | 0.984 | 1.240 | 0.674 | 190,050 |
| Fashion CNN | 17.791 | 17.805 | 3.035 | 5.550 | 42,175 |
| CIFAR MLP | 4.174 | 2.456 | 3.943 | 2.026 | 63,188 |
| CIFAR CNN | 26.953 | 27.469 | 5.002 | 7.881 | 25,590 |

Across all six measured batches ORT8 was fastest on both MLPs and ORT FP32 on both CNNs. Torch8 first outpaced Torch at the sampled sizes of 128 for Fashion MLP and 8 for CIFAR MLP. These points bound a possible crossover and do not locate an exact threshold.

### Export verification and trade-offs

Reloaded PyTorch outputs matched their corresponding in-memory models exactly. ORT FP32 agreed on every top class with Torch FP32 and had maximum absolute logit error below 0.000024. Test accuracy and agreement used batch 128 including the final partial batch. Dynamic activation ranges may change with other batch compositions.

On CIFAR CNN, ORT8 cut the 1,075,995-byte ONNX file to 278,683 bytes but reduced accuracy from 69.24% to 65.88% and agreed on 88.76% of labels. Its median and P95 were 7.774 and 8.502 ms versus 4.875 and 5.740 ms for float ONNX. Float export took 76.1 ms and incremental quantisation 248.9 ms. Loading took 2.82 and 3.27 ms respectively. These setup times are individual observations. Each runtime.csv includes all four exports.

---

## 10   Isolated memory profiles

Each measurement starts a new process with one inference runtime and a batch of 128 images. We collected three repeats for four CPU engines and PyTorch FP32 on CUDA for each task, giving 60 workers. After importing the framework and preparing the batch, we measured baseline resident set size (RSS), loaded the model, then sampled RSS during forty calls. A background thread requested readings every millisecond. The worker also sampled after every call.

### CIFAR CNN on CPU

Values are medians in MiB. Each column uses its own median. Inference delta subtracts post-load RSS from the sampled peak within each run. Tensor bytes count PyTorch weights and biases or ONNX graph initializers.

| Engine | Tensor MiB | Baseline | Loaded | Peak | Inference delta |
|---|---:|---:|---:|---:|---:|
| Torch | 1.025 | 558.54 | 561.61 | 580.95 | 19.68 |
| Torch8 | 0.271 | 557.89 | 564.41 | 584.52 | 20.20 |
| ORT | 1.025 | 51.16 | 57.29 | 82.59 | 25.30 |
| ORT8 | 0.259 | 51.10 | 57.41 | 65.62 | 8.21 |

The ONNX INT8 graph used less incremental RSS than float ONNX in this case, despite slower inference. Torch8 had smaller weight tensors than Torch yet a slightly higher sampled inference delta. Its three readings ranged from 20.11 to 20.33 MiB compared with 19.34 to 19.77 MiB for Torch.

### GPU and measurement uncertainty

On the RTX 4050 Laptop GPU, the CIFAR CNN FP32 probe recorded median allocated memory of 11.65 MiB and peak allocated memory of 27.65 MiB. Median reserved and peak reserved memory were both 44 MiB. Peaks were reset after input placement and before loading. Synchronisation ensured calls completed before readings.

RSS includes imports, page reuse, runtime buffers and temporary allocations. The PyTorch path imports the project model stack while the ONNX path loads the graph directly. Baselines therefore differ. Short peaks can escape sampling and lifetime working-set peaks include unrelated startup activity. GPU counters cover PyTorch-managed device allocations. None of these measurements directly equals file length or the exact memory attributable to the model.

---

## 11   Limitations and next experiments

### Threats to validity

The four cases use small networks, one split and ten-class images. The CIFAR MLP is a deliberately simple baseline. No augmentation or large-scale architecture search was attempted. The CNNs differ from the MLPs in parameter count, topology and baseline accuracy. These comparisons cannot isolate convolution as a causal explanation.

Using the same validation data to select a checkpoint and inspect up to 256 assignments can favour chance winners. V1 results informed the project direction. Secondary validation runs and output protection are exploratory. The 100 budget comparisons share networks and inputs. Their success fraction describes this grid and has no independent-trial interpretation.

The deployment study uses one training seed, one laptop and one software environment. Timing order, caching and CPU frequency can move individual results. A single conversion or load time is especially noisy. ONNX operator names indicate graph transformations and cannot establish the exact instruction mix. No native INT4 execution, GPU speed comparison, energy measurement or cross-device replication was attempted.

### Future work

Reserve an additional untouched evaluation split. Test larger architectures and more seeds. Evaluate calibration size and a channel-aware allocator on validation. Compare greedy and exact search with shared caches and repeated timing orders. Use operator traces and a second CPU before explaining why a backend wins. A true low-bit kernel would permit direct INT4 deployment measurements.

### Conclusion

At four bits, per-output scaling improved average reconstruction and accuracy in all four cases for at most 2,944 additional file bytes. Matched training gave the clearest improvement on the CIFAR CNN, though the magnitude varied by seed. Exact enumeration remained practical and exposed costly mistakes by a one-way greedy search. Backend choice depended on workload. Measure the storage record, the reloaded inference graph and the memory of the running process separately.

### Reproduction and disclosure

See the [reproduction guide](reproduction.md), [protocol](v2_protocol.md), [measurements](../results/v2) and [figures](../figures/v2). The work used AI assistance for implementation, evaluation, preparation of figures and writing. It is an independent engineering study.

---

## 12   References and evidence index

1. Han Xiao, Kashif Rasul and Roland Vollgraf. [Fashion-MNIST: a Novel Image Dataset for Benchmarking Machine Learning Algorithms](https://arxiv.org/abs/1708.07747). arXiv:1708.07747, 2017.
2. Alex Krizhevsky, Vinod Nair and Geoffrey Hinton. [The CIFAR-10 dataset](https://www.cs.toronto.edu/~kriz/cifar.html). University of Toronto dataset distribution and description.
3. Benoit Jacob, Skirmantas Kligys, Bo Chen, Menglong Zhu, Matthew Tang, Andrew Howard, Hartwig Adam and Dmitry Kalenichenko. [Quantization and Training of Neural Networks for Efficient Integer-Arithmetic-Only Inference](https://arxiv.org/abs/1712.05877). arXiv:1712.05877, 2017.
4. Yoshua Bengio, Nicholas Léonard and Aaron Courville. [Estimating or Propagating Gradients Through Stochastic Neurons for Conditional Computation](https://arxiv.org/abs/1308.3432). arXiv:1308.3432, 2013.
5. Kuan Wang, Zhijian Liu, Yujun Lin, Ji Lin and Song Han. [HAQ: Hardware-Aware Automated Quantization with Mixed Precision](https://arxiv.org/abs/1811.08886). CVPR 2019. Preprint arXiv:1811.08886.
6. ONNX Runtime. [Quantize ONNX models](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html). Runtime documentation on static and dynamic quantisation, calibration and QDQ graphs.

### How to check the numbers

Each experiment folder contains the same set of measurements. Start with [Fashion MLP](../results/v2/fashion-mlp), [Fashion CNN](../results/v2/fashion-cnn), [CIFAR MLP](../results/v2/cifar-mlp) or [CIFAR CNN](../results/v2/cifar-cnn).

| Evidence | Files |
|---|---|
| Seed scores, file accounting, agreement and MSE | test.csv, summary.csv |
| Epochs, validation and cumulative training time | training.csv |
| Primary validation candidates and decisions | grid.csv, search.csv |
| Replicated searches including the primary seed | all_grids.csv, all_searches.csv |
| Per-call timings, export and load checks | calls.csv, runtime.csv |
| Repeated isolated memory readings | memory.csv |
| Primary labels, predictions and confidence | predictions.npz |

The [V1 record](../README_V1.md) preserves the earlier experiment. Its file format and measurement design differ from V2. Directly compare only rows from the same protocol.
