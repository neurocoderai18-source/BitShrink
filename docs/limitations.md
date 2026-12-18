# Interpretation limits

- One training seed, one dataset and a small dense classifier constrain generalisation. A one-image test difference is 0.01 percentage points. Small differences need repeated trials before drawing broader conclusions.
- No integer-only pipeline is claimed. Unpacking may temporarily require multiple copies. Reconstructed models use full-size working weights. Native8 file size covers portable inputs to backend packing. Backend buffers depend on the CPU. Half tensors alone cannot establish the internal accumulation precision.
- Timing is sequential on a shared laptop. Clock scaling, background work, cache state and dispatch overhead matter. RSS includes previous allocations and cannot establish per-model peak memory savings. No GPU inference comparison was made.
- One outlier sets a whole matrix's step. A layer's weight MSE alone cannot predict its impact on the final decision. Isolated perturbations can interact when combined. The mixed choice tests one heuristic.
- Native execution depends on the installed CPU backend. Unsupported native kernels skip that row. The dynamic Linear interface is version-specific. Keep the tested PyTorch pin when reproducing this implementation.

