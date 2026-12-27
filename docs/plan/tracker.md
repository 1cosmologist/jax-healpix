# Task tracker

Updated 2026-12-27. The [roadmap](README.md) remains the source of task
requirements and dependencies. Check an item only when its stated work is
complete; leave the parent step open until its tests and exit criteria pass.
Update this tracker and the [compatibility ledger](../compatibility.md) with
each handoff. Obtain approval for code changes as required by [AGENTS.md](../../AGENTS.md).

## Roadmap status

- [ ] [00 Reference harness](00-reference.md) — in progress; see below.
- [ ] [01 Layout](01-layout.md) — blocked on 00.
- [ ] [02 Longitude](02-longitude.md) — blocked on 01.
- [ ] [03 Latitude](03-latitude.md) — blocked on 01.
- [ ] [04 Scalar SHT](04-scalar.md) — blocked on 02 and 03.
- [ ] [05 Scaling](05-scaling.md) — blocked on 04.
- [ ] [06 Spin](06-spin.md) — needs 04 and the scaling design from 05.
- [ ] [07 Analysis](07-analysis.md) — needs 04 and 06 for polarization.
- [ ] [08 Pixels](08-pixels.md) — blocked on 01; can proceed alongside 02 and 03 afterward.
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
  per-call peak live memory, plan-cache behavior and GPU evidence remain pending;
  there is no candidate implementation yet. Qualify the production thread
  configuration before performance claims.
- [x] Obtain matching healpy and DUCC source archives, verify checksums and
  record license evidence and recovery URLs in [references.md](references.md).

### 00 exit criteria

- [x] Run the reference-only tests twice in fresh processes, including the
  NSIDE 2 geometry, monopole, complex m=1, uniform adjoint and polarized cases.
- [x] Probe iteration defaults, spin-zero signs, invalid M, UNSEEN, masked arrays
  and output shapes.
- [x] Exercise the runner on healpy `alm2map`, `map2alm`, `ang2pix` and `alm2cl`;
  provide the fixture manifest and raw CPU baseline records.

## Evidence and deviations

- The package is a scaffold with no numerical HEALPix functions. The
  reference-only tests and CPU baselines compare healpy, DUCC and independent
  analytic or SciPy calculations; they do not measure a JAX implementation.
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

Continue the per-entry reference contract audit and benchmark instrumentation.
Use the specified conda Python and keep reference-only tests offline. Step 01
is the next algorithmic task after 00. Exclude NSIDE 3 from test cases as
requested; other planned non-power-of-two RING cases are unchanged. The
compatibility ledger is not evidence that a JAX numerical API is implemented
or verified.
