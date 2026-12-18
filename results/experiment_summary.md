# BitShrink · test results

Mean latency on one CPU thread.

- FP32 (FP32) · 88.90% accuracy, 1.00× compression, 0.0745 ms at batch 1.
- FP16 (FP16) · 88.89% accuracy, 2.00× compression, 0.1736 ms at batch 1.
- INT8 (FP32 reconstructed) · 88.93% accuracy, 3.97× compression, 0.0700 ms at batch 1.
- Native8 (dynamic INT8) · 88.93% accuracy, 3.97× compression, 0.3489 ms at batch 1.
- INT4 (FP32 reconstructed) · 87.60% accuracy, 7.86× compression, 0.0748 ms at batch 1.
- Mixed (FP32 reconstructed) · 88.27% accuracy, 4.53× compression, 0.0729 ms at batch 1.
- INT2 (FP32 reconstructed) · 11.24% accuracy, 15.39× compression, 0.0693 ms at batch 1.