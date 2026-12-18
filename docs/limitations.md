# Interpretation limits

- Five initialisation and shuffle seeds share one fixed split, architecture, dataset and laptop. The test set was already examined before the extension. Selection uses validation only, but generalisation to a genuinely new domain or fresh holdout remains unknown. Seed SD measures training variation conditional on the same examples.
- Accuracy changes of one test image equal 0.01 percentage points. A small paired mean does not establish statistical equivalence. Configurations tested on fewer than five seeds are selection-dependent subsets. A missing SD for a single observation is intentional.
- Native8 uses dynamic quantised linear layers with floating-point boundaries. Inputs grouped differently can receive different activation scales. Reconstructed variants retain FP32 working weights. State dictionaries and portable archive sizes exclude runtime backend buffers. Half tensors alone do not establish accumulator precision.
- Post-block process RSS includes data, all models, libraries, caches and retained allocations. Its maximum sampled value cannot identify individual model peak memory. Measurements exclude startup, loading, input conversion, decoding and postprocessing. No GPU timing comparison was made.
- The operating system, power state, thermal throttling and scheduling can shift the apparent crossover. Five blocked rounds are not independent machines. The follow-up samples additional discrete sizes near the observed transition. It cannot guarantee an exact threshold.
- The INT2 validation diagnostic changes the grid and clipping range. It does not implement a new packed deployment format. The same validation set was used for early checkpoint selection and layer search.
- Native support depends on the PyTorch version and backend. Loading a dynamic state can issue a TypedStorage deprecation warning in this build. Keep the tested version pins when reproducing the study.

