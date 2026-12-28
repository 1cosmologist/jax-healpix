# Latitude optimization handover

The latitude queue through L7 is closed as experiments; L6 was skipped after
L5 failed its numerical gate. Longitude F1–F4 were previously assigned to
another agent; the user subsequently approved taking over the longitude
experiments, with F4 conditional on F3. Do not infer full healpy parity from
the stage measurements. The
[tracker](tracker.md#optimization-queue) links the raw evidence and records
the remaining roadmap.

Use `/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python`, enable JAX x64, keep
reference tests offline, and exclude NSIDE 3. [AGENTS.md](../../AGENTS.md)
requires a described plan and approval before code changes. Preserve the
existing working tree: latitude sources, tests and plans were already
untracked when P0 began, and subsequent results are also uncommitted. The
[P0 snapshot](../../benchmarks/results/p0_baseline/README.md) records HEAD,
tracked differences and the original untracked files.

## Tests and decisions

| Task | Validation and outcome |
|---|---|
| L1 hemisphere pairing | Tested both directions against the general path and DUCC, including N=1, N=5, odd limits, truncated orders, ragged tiles, batches, parity modes, north/south/equator impulses, complex adjoints, input and angle gradients, and NaN isolation. Retained as explicit HEALPix functions. [Evidence](../../benchmarks/results/l1_pairing/README.md). |
| L2 order blocks | Tested schedule coverage and packed indices, both paths and directions against DUCC, M=0/partial/full, exact and ragged blocks, batches, adjoints, gradients, NaN isolation and degree-2700 seed recovery. Retained as an explicit `order_block_size` option; rectangular traversal remains the default. Large blocks severely regress M=0. [Evidence](../../benchmarks/results/l2_blocks/README.md). |
| L3 coefficient reuse | Eleven candidate tests covered scalar factors, boundaries and random indices, plan reuse with changed inputs, both traversals/directions, adjoints, gradients and degree-2700 recovery. The candidate's full suite passed 225 tests. Rejected the plan after gains failed to repeat; on-demand coefficients remain. Candidate source and records are archived. [Evidence](../../benchmarks/results/l3_coefficients/README.md). |
| L4 conditional scaling | Eight focused tests covered scale thresholds, zeros, subnormals, mixed blocks, poles, near-turning points, NaN isolation, gradients, L=2700/M=400 seed recovery and N=1024 selected L=3071 rings. Retained as explicit `scaling_fast_path=True`; original recovery remains the default because the N=128 rectangular transpose regressed. [Evidence](../../benchmarks/results/l4_scaling/README.md). |
| L5 paired recurrence | Fifteen tests verified small basis matrices, parity tails, transformed synthesis/transpose and the L=2700/M=400 turning point. The L=3071/M=0 near-pole accuracy gate is an expected failure: relative L2 was 2.015e-10 against the 1e-10 limit. The existing one-degree path also failed that fixture at 1.993e-10. No production recurrence was switched. [Derivation](../paired-recurrence.md), [fixture](../../benchmarks/results/l5_paired_recurrence/README.md). |
| L6 paired recurrence benchmark | Skipped, as required when the L5 numerical prerequisite fails. No compiled paired-recurrence candidate was benchmarked. |
| L7 profile | Checked both profiled directions against DUCC. Gradient diagnostics checked autodiff and whole-transform checkpointing against the existing conjugated transpose, theta VJP against JVP, and finite differences at N=8/16. At N=64 the compiler reported 369 MB for input autodiff, 3.0 MB for the explicit transpose and 1.70 GB for theta autodiff; these are not peak live memory. N=128 was compile-only. [Evidence and handoff](../../benchmarks/results/l7_profile/README.md). |

Run the full suite with:

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python -m pytest -q -p no:cacheprovider
```

The latest full run passed 237 tests with the one documented L5 expected
failure. A subsequent run of `tests/test_latitude.py`,
`tests/test_latitude_blocks.py`, `tests/test_latitude_scaling.py` and
`tests/test_paired_recurrence.py` passed 76 tests with that one expected
failure. L3's rejected tests are retained in its candidate archive, not the
current test tree. The stage benchmark uses DUCC because the composed
healpy-equivalent transform is not yet implemented.

## Integration and open risks

The arbitrary-angle `alm_to_modes` and `modes_to_alm` functions are the
general control and retain independently variable angle derivatives. The
explicit `healpix_alm_to_modes` and `healpix_modes_to_alm` functions accept
static `nside`, `lmax`, `mmax`, `tile_size`, `order_block_size`, and
`scaling_fast_path`. No coefficient plan or automatic dispatch is selected.
For full-order CPU cases, B=128 with conditional scaling improved both
directions at N=128 and 256 in repeats; do not generalize that result to M=0,
other sizes or GPU. At N=256 the first combined candidate medians were
0.790/0.729 s versus 1.440/1.063 s for the paired rectangular original
(synthesis/transpose); the candidate remained 19.31/22.58 times DUCC.

The existing near-pole L=3071 accuracy failure needs separate numerical
follow-up before qualifying the paired recurrence. The theta-gradient HLO
contains tile × order-block × degree-chunk history; N=128 compiler-reported
theta-gradient temporaries were 7.72 GB, without execution. Investigate a
separately validated input-adjoint rule using the existing transpose while
preserving theta derivatives and forward-mode support. Whole-transform
checkpointing did not reduce the reported input-gradient buffers. Peak live
memory, larger gradient runs, actual JAX worker/compilation counts, tuned CPU,
FP64 GPU and end-to-end healpy performance remain unmeasured.
