# BitShrink · test results

Test accuracy at batch 128. Mean latency on one CPU thread.

- FP32 (FP32) · 88.90% accuracy, 1.00× compression, 0.0860 ms at batch 1.
- FP16 (FP16) · 88.89% accuracy, 2.00× compression, 0.1744 ms at batch 1.
- INT8 (FP32 reconstructed) · 88.93% accuracy, 3.97× compression, 0.1083 ms at batch 1.
- Native8 (dynamic INT8) · 88.93% accuracy, 3.97× compression, 0.3460 ms at batch 1.
- INT4 (FP32 reconstructed) · 87.60% accuracy, 7.86× compression, 0.0848 ms at batch 1.
- Mixed (FP32 reconstructed) · 88.27% accuracy, 4.53× compression, 0.1157 ms at batch 1.
- INT2 (FP32 reconstructed) · 11.24% accuracy, 15.39× compression, 0.0919 ms at batch 1.
- Grid848 (FP32 reconstructed) · 88.86% accuracy, 4.52× compression, 0.0934 ms at batch 1.