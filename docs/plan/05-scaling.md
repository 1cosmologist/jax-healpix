# 05 · Resolve scaling risks before expanding the transform

**Needs 04.** Keep its reference path in tests. Change one bottleneck at a time and rerun the numerical suite after each change.

1. Profile compiled program size, number of FFT lengths, peak temporaries, kernel launches and time by stage. Compare exact grouped FFTs with bucketed Bluestein convolution for differing polar lengths. For the latter, retain each ring's own chirp and pad the convolution to at least 2n−1. Reuse chirps. Compare against 02 including prime factors and alias collisions. Select by measured compile, memory and execution cost.
2. Exploit north/south parity (−1)^(ℓ+m) for scalar latitude work. Count the equator once. Tune fixed tiles, scan loops and reductions. Avoid recompilation per order and unrolled Python loops over rings. Bound inactive triangular work. Introduce polar skipping only with quantified error limits and a comparison with skipping disabled.
3. Budget O(N²) total storage at L proportional to N and O(N³) or better arithmetic. Include plan cache, batching, gradients and compilation in the memory report. Checkpoint or implement validated linear transpose rules if reverse mode retains recurrence history. Keep device-specific tuning behind the same pure interface.

**Tests and exit** — Re-run 02–04 with incomplete tiles, varying batch sizes and repeated calls. Compare alias-heavy caps, near-zero modes and high L. Run the validation matrix on CPU and an FP64-capable GPU. Compare healpy scalar synthesis and iter=0 analysis, plus DUCC. Deliver profiles, selected tile strategy, peak bytes, compile counts, ratios and unresolved gaps. If slower, identify the dominant stage and schedule a measured revision. Keep the parity gate open until it passes.
