# Task tracker

Updated 2026-12-27. The [roadmap](README.md) remains the source of task
requirements and dependencies. Check an item only when its stated work is
complete; leave the parent step open until its tests and exit criteria pass.
Update this tracker and the [compatibility ledger](../compatibility.md) with
each handoff. Obtain approval for code changes as required by [AGENTS.md](../../AGENTS.md).

## Roadmap status

- [ ] [00 Reference harness](00-reference.md) — in progress; see below.
- [ ] [01 Layout](01-layout.md) — implementation and initial comparisons complete; qualification remains open.
- [x] [02 Longitude](02-longitude.md) — small-FP64 implementation and stage checks complete; 01 qualification deferred by user.
- [x] [03 Latitude](03-latitude.md) — FP64 stage checks complete; scaling and full-transform qualification remain open.
- [x] [04 Scalar SHT](04-scalar.md) — scalar integration and baseline complete; see below.
- [ ] [05 Scaling](05-scaling.md) — Step 04 complete. Run [E1–E3](05d-cpu.md) before full qualification.
- [ ] [06 Spin](06-spin.md) — needs 04 and the scaling design from 05.
- [ ] [07 Analysis](07-analysis.md) — needs 04 and 06 for polarization.
- [ ] [08 Pixels](08-pixels.md) — all slices implemented; boundary-tie compatibility and performance qualification remain open.
- [ ] [09 Maps and regions](09-maps.md) — blocked on 08.
- [ ] [10 Spectra](10-spectra.md) — blocked on 06, 07 and 08.
- [ ] [11 Rotation](11-rotation.md) — blocked on 06 and 08.
- [ ] [12 Files](12-files.md) — blocked on 01 and 08.
- [ ] [13 Release](13-release.md) — blocked on 00–12.

## Step 00 detail

### 00.1 Package and inventory

- [x] Create minimal package metadata, documented test setup and separate test
  and reference dependencies.
- [x] Verify the package imports without healpy or DUCC and does not change the
  caller's JAX x64 setting.
- [x] Start a healpy 1.18.1 inventory with top-level names, locally documented
  submodule entries, signatures, defaults, intended owners and display exclusions.
- [x] Check documented autosummary entries against the 1.18.1 release and
  snapshot static source evidence for all 209 inventory entries, including
  Python or Cython locations for callable and class entries.
- [ ] Complete behavioral contracts for every entry: native and delegated
  exceptions, data requirements, mutation, warnings and deprecated aliases
  still need review or executable probes. Static indicators are not proof that
  a function does or does not access data or mutate inputs.

### 00.2 Fixtures and independent reference

- [x] Add reusable analytic modes, seeded packed alms, maps, T/Q/U and masks.
- [x] Add independent SciPy spherical-harmonic sums with explicit angle
  conventions, provenance and regeneration instructions. The fixtures are
  generated in memory and do not redistribute external data.

### 00.3 Benchmarks and sources

- [x] Record reference CPU baselines and raw samples with the runner in
  [benchmarks](../../benchmarks/README.md).
- [x] Record and validate per-component, ring, degree and order reference errors
  at NSIDE 256, 512 and 1024. Repeat the close NSIDE 256 scalar comparison in
  a fresh process.
- [ ] Complete benchmark instrumentation: actual JAX compilation counts,
  per-call peak live memory, plan-cache behavior and GPU evidence remain pending.
  The layout candidate has initial timings; qualify production threading before
  performance claims.
- [x] Obtain matching healpy and DUCC source archives, verify checksums and
  record license evidence and recovery URLs in [references.md](references.md).

### 00 exit criteria

- [x] Run the reference-only tests twice in fresh processes, including the
  NSIDE 2 geometry, monopole, complex m=1, uniform adjoint and polarized cases.
- [x] Probe iteration defaults, spin-zero signs, invalid M, UNSEEN, masked arrays
  and output shapes.
- [x] Exercise the runner on healpy `alm2map`, `map2alm`, `ang2pix` and `alm2cl`;
  provide the fixture manifest and raw CPU baseline records.

## Step 01 detail

- [x] Add size/order helpers, RING descriptors, RING and NESTED `pix2ring`,
  packed-alm indexing and resizing; document the plan for steps 02 and 03 in
  [layout.md](../layout.md).
- [x] Compare small power-of-two and non-power-of-two RING geometries (excluding
  NSIDE 3), large metadata, truncated modes, invalid inputs, JIT and batching
  against healpy and DUCC. Verify resize JVP/VJP and x64-disabled behavior.
- [x] Record 20-sample NSIDE 256, 512 and 1024 CPU layout comparisons; include
  one- and four-thread environment settings at 256. Record compilation,
  transfers and eager and compiled timings where available.
- [ ] Complete the reference contracts and compatibility qualification for
  step 01; see the [ledger](../compatibility.md) for known differences.
- [ ] Complete performance qualification and instrumentation: actual JAX worker
  count, compilation count, peak live memory, GPU and production threading are
  unmeasured. Steps 02 and 03 consume the documented layout.

The expanded geometry test checks every RING and NESTED pixel at NSIDE 32, 64,
128, 256 and 512 against healpy; all 13 cases passed. The x64 one-thread full
suite passed 121 tests. The earlier geometry suite passed 12 tests in both one-
and four-thread environments. A Meson install into a temporary prefix imported
and exercised the installed modules.

The original one-thread NSIDE 256 run measured 757.40 µs for the synchronized
public `ringinfo` call with host input and device output. After compiling its
shared kernel and moving eager checks to the host, the same path measured
49.88 µs (49.71 µs in a fresh-process repeat), versus 6.92 µs for healpy.
The validated public host-to-host call measured 77.35 µs (67.71 µs in the
repeat). The first public call, after backend initialization, took 102.64 ms
and included compilation. At NSIDE 512 and 1024, synchronized public calls
measured 69.33 and 75.38 µs versus healpy's 11.92 and 21.90 µs. Original and
updated raw samples are in [benchmarks/results](../../benchmarks/results).
These CPU measurements do not establish performance parity: public host-to-host
calls remain slower, actual JAX worker count is unknown, and GPU behavior has
not been measured.

## Step 02 detail

- [x] Implement the unweighted, packed-real longitude operators using the step
  01 ring geometry, batched equatorial FFTs and exact paired-cap FFTs. Record
  the phase, axis and aliasing contract in [longitude.md](../longitude.md).
- [x] Compare each direction with direct sums and DUCC, including shifted rings,
  DC, Nyquist, impulses, sinusoids, and colliding orders above ring length.
  Check the adjoint identity, JIT, batches, JVPs and reverse-mode gradients.
- [x] Record separate 20-sample, one-thread CPU stage measurements for both
  caps and equatorial rings, plus full-map measurements, at NSIDE 4, 8 and 16.
  At these sizes, full-map JAX compilation rose from 0.088 to 0.226 seconds
  for map-to-mode and from 0.146 to 0.438 seconds for mode-to-map. The NSIDE
  16 warm device medians were 2.52 and 3.97 times DUCC respectively; the
  compiled host-to-host ratios were 4.52 and 5.46. The [raw records](../../benchmarks/results)
  include compilation, transfers and both regions. These small CPU cases are
  not performance parity claims; actual JAX worker count, per-call peak live
  memory, production threading and GPU behavior remain unmeasured.

The cap implementation specializes each ring length while tracing. Scaling
and bounded compilation remain work for step 05. The end-to-end impact on
healpy-equivalent transforms can only be measured after step 04. The user
explicitly deferred the remaining 00 and 01 work; the 02 checkmark does not
qualify those steps. The x64 one-thread full suite passed 161 tests; a Meson
install into a temporary prefix imported and exercised the longitude module.

## Step 03 detail

- Implemented unweighted complex128 synthesis and transpose with scaled
  recurrence states and ring tiling. The [latitude contract](../latitude.md)
  records the basis, packed axes and limitations for step 04.
- The dedicated suite passed 16 tests, including SciPy modes, both directions
  against DUCC, project ring geometry, truncated orders, JIT, batching,
  adjoints, derivatives, full rings at NSIDE 128 and 256, and recovery of a
  tiny polar diagonal at degree 2700. NSIDE 512, L=M=1535 passed a separate
  full-ring accuracy run. The full suite passed 177 tests with x64 and
  one-thread environment settings. A temporary Meson installation was exercised.
- With one-thread environment settings and DUCC explicitly using one thread,
  NSIDE 128 relative L2 errors were 2.09e-13 and 1.67e-13, and NSIDE 256
  errors were 3.63e-13 and 5.96e-13, for synthesis and transpose respectively.
  At NSIDE 512 they were 9.44e-13 and 8.07e-13, with peak-scaled maximum
  errors 2.17e-11 and 5.27e-12. These random full-ring FP64 cases meet the
  planned global accuracy budgets, not a general accuracy guarantee.
- Five synchronized samples at NSIDE 128 gave warm median stage times of
  1.022 and 1.078 seconds, 157 and 215 times DUCC. At NSIDE 256 the medians
  were 8.991 and 8.917 seconds, 217 and 269 times DUCC. The NSIDE 512
  accuracy-only run took 65.98 and 68.23 seconds for the first execution;
  those single calls are not benchmark medians. The stage is far from CPU
  performance parity in these cases; end-to-end healpy performance remains
  unknown until step 04. Actual JAX worker count, tuned production threading,
  GPU behavior and per-call peak live memory remain unmeasured.
- Compiler-reported temporary buffers grew from 3.15 and 4.53 MB at NSIDE 128
  to 50.35 and 70.02 MB at NSIDE 512. These figures exclude inputs, outputs
  and unmeasured runtime overhead; they are not peak live-memory measurements.
  Full records and error breakdowns are in [benchmarks/results](../../benchmarks/results).

The latitude recurrence has since been changed to update all orders together
in one degree scan per ring tile. The implementation also uses multiplication
by exact powers of two for rescaling and a 256-ring default tile. At NSIDE 256,
five-sample warm medians fell from 8.991 to 1.675 seconds for synthesis and
8.917 to 1.759 seconds for the transpose; these comparisons include all three
changes. The updated directions were 52 and 69 times one-thread DUCC, and
their relative L2 errors remained 3.63e-13 and 5.96e-13. Compiler-reported
temporary buffers were 23.66 and 31.61 MB; peak live memory is unmeasured.

An additional five-sample diagnostic held the tile and rescaling code fixed
and compared the old and new loop structures before the NaN isolation fix.
At NSIDE 256, synthesis
medians fell from 2.231 to 1.665 seconds and transpose medians from 2.842 to
1.743 seconds. Its [raw timings](../../benchmarks/results/latitude_vectorization_ab_threads1.json)
are retained, but the temporary copy of the old implementation is not part of
the repository. Neither comparison establishes GPU or healpy performance.
The vectorized code also passes full-order degree-3071 comparisons against
DUCC on nine NSIDE 1024 rings, including both polar regions and the equator;
this is a selected-ring accuracy check, not a full-resolution timing. At NSIDE
512, one first execution per direction took 14.29 and 14.06 seconds, versus
65.98 and 68.23 seconds for the old implementation's single calls. The new
compiler-reported temporary buffers were 72.48 and 97.83 MB, versus 50.35 and
70.02 MB before; neither set measures peak live memory. The single calls are
not a repeated timing benchmark. A subsequent five-sample NSIDE 512 run gave
warm medians of 13.325 and 13.454 seconds, 59 and 75 times one-thread DUCC;
relative L2 errors were 9.44e-13 and 8.07e-13. The revised latitude suite
passed 19 tests, the full suite passed 180, and a temporary Meson installation
was exercised.

## Step 04 detail

- Added FP64 RING scalar `alm2map` and uniform `map2alm(iter=0)` on top of the
  unweighted paired latitude and longitude stages. The public default of three
  analysis iterations is retained and rejected until implemented. Unsupported
  options and the unmasked-input requirement are documented in the
  [scalar contract](../scalar.md) and [compatibility ledger](../compatibility.md).
- The focused scalar suite passed 17 cases with x64 enabled and one-thread
  environment settings. These compare both directions with healpy and DUCC,
  direct harmonic sums, selected modes, round trips, JIT, batching, adjoints
  and gradients. It includes NSIDE 1, 2, 4, 5, 8 and 16; NSIDE 3 is excluded.
- The full suite passed 392 tests with three expected failures. A CPU-dispatch
  regression and an expanded x64-disabled check were added during that run;
  those checks and the package import check subsequently passed separately
  (three tests). No change was made to the production code after the full run.
- The [extended validation grid](../../benchmarks/results/s4_scalar/README.md#small-resolution-grid)
  passed both compiled directions against healpy for all 51 distinct planned
  degree/order combinations at those NSIDEs, including truncated orders.
- [Composed measurements](../../benchmarks/results/s4_scalar/README.md) compare
  the rectangular control, blocked candidate, phase reuse and public calls.
  The repeated N=128 full-order synthesis benefit supports a single-map CPU
  dispatch to blocked conditional scaling; analysis retains the control.
  Phase reuse showed no composed gain in its one measured run. Public N=128
  warm medians were 158.33 ms for synthesis and 150.56 ms for analysis,
  respectively 18.82 and 13.21 times healpy. Relative L2 errors were 2.66e-14
  and 2.65e-14. GPU, tuned production threading, peak live memory and actual
  compilation counts remain unmeasured; these results do not establish parity.
- A subsequent [ten-thread-available comparison](../../benchmarks/results/s4_scalar_10threads/README.md)
  measured the same NSIDE 128 inputs across JAX, healpy and DUCC. Warm synthesis
  medians were 139.4, 1.63 and 1.55 ms; analysis medians were 151.5, 2.45 and
  1.42 ms. Average process CPU use ranged from 3.25 to 7.66 cores depending on
  library and direction, so availability did not mean ten cores were fully
  occupied. These are CPU observations, not GPU or production qualification.

## Step 08 detail

- Added RING and NESTED coordinate conversions, face coordinates, ordering and
  reordering, boundaries, maximum pixel radius, neighbors and interpolation.
  The [pixel contract](../pixels.md) documents static arguments, x64, tracing,
  masks and output differences.
- The healpy-style tests compare all small pixel centers, face coordinates,
  permutations, boundaries and neighbor order against healpy and DUCC where
  available, and random angle and interpolation inputs against healpy. Sparse
  edge and corner cases reach NSIDE 2²⁹. JIT, batching and continuous
  derivatives are checked. NSIDE 3 remains excluded.
- With x64 and one-thread environment settings, the full suite passed 459
  tests with five expected failures (three pre-existing and two new). An
  additional broadcast longitude/latitude test added after that run passed
  separately. Both used the prescribed conda Python and `python -m pytest -q`.
- Exact `vec2pix` boundary ties can choose a different adjacent pixel; exact
  pixel-center interpolation can choose different zero-weight neighbors.
  Expected-failure tests retain both comparisons. Interpolated values at the
  tested centers agree with healpy. Masked maps are not accepted for reordering
  or interpolation; complete exception and shape compatibility remains open.
- [Conversion timings](../../benchmarks/results/pixels_08a/README.md) compare
  one million inputs and scalar calls. [Geometry timings](../../benchmarks/results/pixels_08bc/README.md)
  compare 100,000 inputs and a full NSIDE 256 reorder. In one CPU run, public
  `get_all_neighbours` was 10.4 times healpy; public `pix2ang` was 1.32 times
  healpy at one million inputs. Actual JAX worker counts, tuned CPU execution,
  peak live memory, compilation counts and GPU performance remain unmeasured.
  These results do not establish parity.

## Evidence and deviations

- Step 00's reference-only tests and original CPU baselines compare healpy,
  DUCC and independent analytic or SciPy calculations. They do not measure the
  JAX implementation added in step 01.
- The initial package used setuptools; at the user's request it was changed to
  Meson with `meson-python`. The roadmap did not prescribe a build backend.
  Meson owns the current `0.0.0` version. The documented conda environment has
  Meson and Ninja but does not have `meson-python` installed; the wheel and
  editable-install checks used a locally cached backend without modifying that
  environment. Build isolation may need network access.
- The current reference-only suite passed 87 tests in each of two fresh
  processes, and the full suite passed 89 tests with x64 enabled and one CPU
  thread. The earlier run had 101 reference tests and 103 total before the
  NSIDE 3 cases were removed. The
  package and JAX timing tests also passed with x64 disabled and four threads.
  A Meson wheel and editable install were checked in temporary locations.
- The inventory initially marked numerical `line_integral_convolution` as
  display-only. It has been corrected to pending step 09, which includes its
  numerical behavior while excluding rendering. No change to the planned scope
  is intended.
- The NSIDE 256 one- and four-thread runs and NSIDE 512 and 1024 four-thread
  runs are recorded under `benchmarks/results`, with separate error breakdowns.
  The NSIDE 1024 comparison's worst component relative L2 error was 3.63e-13
  and worst peak-scaled absolute error was 1.31e-11. The 20-sample NSIDE 256
  one-thread scalar synthesis repeat changed the healpy median by 0.0% and
  DUCC median by −1.2%. The NSIDE 1024 run used a 12 GiB preflight limit.
  JAX reported one CPU device despite an Apple M1 Max GPU being present; its
  GPU driver was not queried. GPU performance and parity remain unmeasured.
  No performance claims are made.
- A NumPy masked array's fill value affects healpy `map2alm`: default-filled
  masks do not behave like `UNSEEN`-filled masks. A previous probe found that
  healpy's `ringinfo` aborts at NSIDE 3. The user requested that NSIDE 3 be
  excluded from test cases; that probe and the NSIDE 3 grid cases were removed.
  See the [ledger](../compatibility.md) for the historical observation.

## Optimization queue

Use the [shared checks and decision rules](05-scaling.md) for every row.
Record the selected variant or reason for rejection and link the evidence
beside each completed item. A completed experiment does not certify parity.

- [x] [P0](05-scaling.md#p0-reproduce-the-baseline) Freeze and profile the existing stages. [Evidence and baseline snapshot](../../benchmarks/results/p0_baseline/README.md).
- [x] [L1](05a-latitude.md#l1-pair-the-hemispheres) Pair the hemispheres; retain the explicit HEALPix path in both directions. [Timings, accuracy and memory](../../benchmarks/results/l1_pairing/README.md).
- [x] [L2](05a-latitude.md#l2-traverse-order-blocks) Evaluate order blocks; retain the rectangular default and an explicit comparison path. [Timings, schedule and memory](../../benchmarks/results/l2_blocks/README.md).
- [x] [L3](05a-latitude.md#l3-reuse-coefficients) Evaluate coefficient reuse; retain on-demand calculation. [Timings, accuracy and decision](../../benchmarks/results/l3_coefficients/README.md).
- [x] [L4](05a-latitude.md#l4-separate-scaling-paths) Evaluate conditional scale recovery; retain it as an explicit option. [Timings, branch frequency and accuracy](../../benchmarks/results/l4_scaling/README.md).
- [x] [L5](05a-latitude.md#l5-derive-the-paired-recurrence) Derive and test the paired recurrence; the near-pole numerical gate failed. [Evidence](../../benchmarks/results/l5_paired_recurrence/README.md).
- [x] [L6](05a-latitude.md#l6-benchmark-the-paired-recurrence) Skipped: the L5 accuracy prerequisite failed; no compiled candidate was benchmarked.
- [x] [L7](05a-latitude.md#l7-profile-the-remaining-gap) Profile remaining latency and gradient buffers; hand off explicit path choices and unresolved costs. [Evidence](../../benchmarks/results/l7_profile/README.md).
- [x] [F1](05b-longitude.md#f1-use-real-ffts) Select real analysis and complex synthesis; [timings, accuracy, memory and tradeoffs](../../benchmarks/results/f1_real_fft/README.md).
- [x] [F2](05b-longitude.md#f2-reuse-geometry) Retain an explicit reusable phase table; [setup, reuse, accuracy and memory](../../benchmarks/results/f2_geometry/README.md).
- [x] [F3](05b-longitude.md#f3-verify-one-bluestein-transform) Evaluate a single Bluestein transform; a large shifted synthesis case failed the strict elementwise check, as did the exact control. [Evidence](../../benchmarks/results/f3_bluestein/README.md).
- [x] [F4](05b-longitude.md#f4-batch-the-caps) Skipped because the F3 strict numerical prerequisite failed; no bucketed-cap candidate was implemented. [Failure fixture](../../benchmarks/results/f3_bluestein/README.md#large-ring-failure).
- [x] [04](04-scalar.md) Integrate verified variants and record the chosen paths. [Composed evidence](../../benchmarks/results/s4_scalar/README.md).
- [x] Record the [NSIDE 2048 CPU diagnostic](../../benchmarks/results/s4_n2048_threads10/README.md). Public analysis warm timing was interrupted.
- [ ] [E1](05d-cpu.md#e1-parallelize-independent-order-blocks) Batch independent order blocks on one JAX CPU device.
- [ ] [E2](05d-cpu.md#e2-improve-recurrence-locality) Reduce recurrence state traffic and measure CPU seconds.
- [ ] [E3](05d-cpu.md#e3-balance-orders-across-logical-cpu-devices) Compare balanced sharding on 1, 2, 4, 8 and 10 devices.
- [ ] [Q1](05-scaling.md#q1-qualify-the-composed-transform) Qualify accuracy, speed and memory.

## Next handoff

Start [E1](05d-cpu.md#e1-parallelize-independent-order-blocks) at NSIDE 128
and 256. Keep E2 and E3 separate so their effects can be measured.
Pending steps 00 and 01 remain deferred. Keep the [optimization review](05c-optimization-review.md)
for gradient memory, numerical follow-up, GPU profiling and Q1. Step 08's
implementation and its open compatibility and qualification work are above. Keep the outstanding
reference, instrumentation and compatibility work open. Use the specified
conda Python and keep reference-only tests offline. Exclude NSIDE 3 from test cases as requested; other planned
non-power-of-two RING cases are unchanged. The compatibility ledger records
partial behavior, not full healpy compatibility.
