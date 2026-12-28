# NSIDE 2048 scalar CPU diagnostic

2026-12-27 Pacific, revision `0cc3783`, Apple M1 Max, ten logical CPUs.
FP64 RING, L=M=6143, 50,331,648 pixels, one field, uniform analysis with
`iter=0`. JAX 0.9.0.1, healpy 1.18.1, DUCC 0.37.1. OpenMP and DUCC each
had ten threads available, OpenBLAS one, passive OpenMP waits and no XLA
flags. The DUCC pool reported ten threads. JAX exposed one CPU device.

## Same-input comparisons

Each row links to a separate process log. Times are seconds. Each library
had one first call followed by one warm call. JAX timings used synchronized
resident arrays and excluded lowering, compilation and transfers.
The last public analysis warm call was stopped on request. Its first call
passed accuracy checks. No missing value was estimated.

| Variant | JAX first | JAX warm | healpy warm | DUCC warm | JAX warm CPU seconds | JAX warm average cores |
|---|---:|---:|---:|---:|---:|---:|
| [Public synthesis](public_synthesis.jsonl) | 486.13 | 469.57 | 2.128 | 1.964 | 2092.64 | 4.46 |
| [Blocked synthesis](blocked_synthesis.jsonl) | 400.14 | 373.18 | 2.015 | 1.846 | 1062.97 | 2.85 |
| [Public analysis](public_analysis.jsonl) | 428.59 | — | 2.989 | 1.624 | — | — |
| [Blocked analysis](blocked_analysis.jsonl) | 321.90 | 318.83 | 3.167 | 1.729 | 889.50 | 2.79 |

The temporary diagnostic used [scalar.py](../../scalar.py)'s seed 1729,
input generation order and public and blocked variants. It measured process
CPU time divided by elapsed time for each call. This estimates average
busy cores. It cannot identify physical cores or the JAX worker count.
DUCC used RING synthesis and adjoint synthesis with pixel area applied
once for analysis. All completed JAX calls passed the global error checks
against healpy. Relative L2 was about 1.05e−12 for synthesis and 1.06e−12
for analysis. The logs include compilation times and process peak RSS
in bytes, which includes compiler allocations.

## Independent reference medians

[reference.json](reference.json) contains the separate five-sample medians
after three warmups from [reference.py](../../reference.py). That runner
generates three fields and selects the first for the scalar cases, so the
inputs differ from the single-field diagnostic. Synthesis took 2.699 s
for healpy and 2.504 s for DUCC. Analysis took 3.195 s and 1.713 s.
Use the same-row measurements above for paired comparisons. Neither run
establishes repeatability for JAX or completes Q1.

See the [assessment and experiment order](../../../docs/plan/05d-cpu.md).
