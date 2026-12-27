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
- [ ] [03 Latitude](03-latitude.md) — ready under the user's deferral of 01 qualification.
- [ ] [04 Scalar SHT](04-scalar.md) — needs 03.
- [ ] [05 Scaling](05-scaling.md) — blocked on 04.
- [ ] [06 Spin](06-spin.md) — needs 04 and the scaling design from 05.
- [ ] [07 Analysis](07-analysis.md) — needs 04 and 06 for polarization.
- [ ] [08 Pixels](08-pixels.md) — ready under the user's deferral of 01 qualification; can proceed alongside 03.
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
  unmeasured. Step 02 consumes the documented layout; step 03 has yet to do so.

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

## Next handoff

The user deferred pending steps 00 and 01. Next, implement step 03 against the
[layout contract](../layout.md), or step 08 independently, after approval of
the relevant plan. Keep the outstanding reference, instrumentation and
compatibility work open. Use the specified conda Python and keep reference-only
tests offline. Exclude NSIDE 3 from test cases as requested; other planned
non-power-of-two RING cases are unchanged. The compatibility ledger records
partial behavior, not full healpy compatibility.
