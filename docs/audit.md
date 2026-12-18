# Technical audit

This review used the original commit c6807e5, a separate copy of its local models and an independent recomputation of the stored results. The original [metrics](../results/original) remain available. The [replay](../results/replay) used a fresh working directory, the same virtual environment and cached dataset, with no starting checkpoints. The replay timing run included ordinary laptop activity.

## Findings by severity

**Critical.** No evidence of test-set fitting, incorrect labels or fabricated compression. The split is a permutation of all 60,000 training indices. The official test set shares no exact pixel arrays with that training pool. This check cannot rule out visually similar products. Training uses a sample-weighted mean loss, aligned integer targets and a gradient reset before each batch. All 535,818 parameters participate.

**Major.** The original fixed-order run could establish a local observation at two batch sizes. It could not locate a crossover or show run-to-run stability. Raw calls were absent, so historical means, percentiles, memory snapshots and conversion durations cannot be remeasured retrospectively. The new protocol records raw calls, rotates block order and repeats the crossover probe. The original single seed and one-layer heuristic also left several trade-offs untested. The extension evaluates all eight assignments and reports paired accuracy changes across five seeds.

**Major robustness issue.** The previous FP16 exception handler covered conversion as well as execution. A failed conversion could leave the previous row's metadata in scope, or load a stale archive. Native errors could silently drop a row after printing. The revised path separates conversion from inference, checks tensor shapes and precision and propagates unexpected failures. Neither failure occurred in the original measurements.

**Minor.** Both INT8 variants originally wrote the same portable format independently. SHA-256 confirmed identical files. That was valid portable storage accounting. The native state size was missing. Saving and reloading the dynamic state now verifies all 10,000 predictions. Measuring native weight error from actual backend weights changes MSE from 4.54751685e-6 to 4.54751719e-6 because the backend dequantises at slightly different precision. Signed codes matched exactly. Other fixes include rejecting malformed packing, invalid scales, FP16 overflow, partial archives and accidental metric broadcasting. The old headline speed ratio for reconstructed weights could be misread as integer acceleration and has been removed.

**Optional improvements.** Profile individual operators, measure peak memory in separate processes, use more datasets and test native low-bit kernels on target devices. The matrix arithmetic costs roughly 535,040 multiply-accumulates per image across all dense variants. Reducing serialized bits alone leaves that count unchanged.

## Reconciliation of seed 42

| Configuration | Original and reloaded accuracy | Portable bytes | Weight bytes | Bias bytes | Other bytes |
|---|---:|---:|---:|---:|---:|
| FP32 | 88.90% | 2,145,813 | 2,140,160 | 3,112 | 2,541 |
| FP16 | 88.89% | 1,074,197 | 1,070,080 | 1,556 | 2,561 |
| INT8 and Native8 | 88.93% | 540,693 | 535,040 | 3,112 | 2,541 |
| INT4 | 87.60% | 273,173 | 267,520 | 3,112 | 2,541 |
| 8/4/4 | 88.27% | 473,877 | 468,224 | 3,112 | 2,541 |
| INT2 | 11.24% | 139,413 | 133,760 | 3,112 | 2,541 |

The separate dynamic state is 542,719 bytes. The original training state dictionary is 2,145,969 bytes. Ratios throughout use the consistently encoded FP32 archive. File length includes alignment, so an extra 1,280 weight bytes for 8/4/8 costs 1,344 bytes on disk.

An independent NumPy check reconstructed signed fields from low-order bits, verified full matrices against rounded checkpoint weights, checked biases and recomputed MAE and MSE. Replaying predictions reproduced all original test and validation scores. Confusion counts, precision, recall, macro F1, confidence and agreement matched the stored outputs. Validation loss recomputed to 0.33029. The retrained seed 42 checkpoint matched all original parameter tensors. Its original training log recorded 14.25 seconds, 92.94% training accuracy and 89.20% validation accuracy at epoch 15. Run durations vary.

The original timing arithmetic gives 4.68 times FP32 latency at batch one and 1.37 times FP32 throughput at 128. The revised sweep gives 4.02 and 1.33 respectively. The clean replay gives 4.26 and 1.35. In both two-model probes Native8 won one of five rounds at 64 and all five at 72. These runs share hardware, software and image order.

## How to challenge the results

- Inspect [individual test changes](../results/study/test.csv). A plus sign in change_pp means higher accuracy. A plus sign in drop_pp means lower accuracy.
- Rebuild each speed ratio from [nanosecond measurements](../results/timings.csv) grouped by batch and variant. The companion [probe](../results/probe_timings.csv) uses fewer models and closer batch sizes.
- Compare [all validation assignments](../results/study/grid.csv) with [selected assignments](../results/study/choices.csv). The scarce resource is portable file size. Other objectives may select different models.
- The prediction gallery takes the first four agreements and first four disagreements in dataset order. These examples illustrate outcomes. Their proportions are intentionally unrepresentative.

The audit used AI assistance and the same machine as the original work. It provides a computational replication, with independent arithmetic checks, rather than external peer review.
