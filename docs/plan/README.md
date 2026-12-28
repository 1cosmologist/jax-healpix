# jax-healpix implementation roadmap

Build a JAX implementation that can replace `import healpy as hp` with `import jax_healpix as hp` for scientific workflows. Keep healpy installed alongside it for comparisons. Exclude plotting, projections for display and interactive visualization. The package name and version target below are proposals. This is a design and handoff, with no implementation or performance claims.

See the [task tracker](tracker.md) for current progress and handoff notes.

**Current priority** — Follow the [CPU assessment and experiments](05d-cpu.md)
in order. First parallelize independent order blocks, then improve recurrence
locality, then test balanced CPU sharding. Review the results before choosing
the Step 06 execution strategy. [Q1](05-scaling.md#q1-qualify-the-composed-transform)
and [Step 08](08-pixels.md) qualification remain open.

## What to build first

Prove scalar synthesis and analysis on real HEALPix rings before expanding the API. Use DUCC's separable operator structure and healpy's public behavior. Preserve libsharp's distinction between an adjoint and weighted analysis. The highest risks are polar FFT lengths, stable high-degree recurrences, and compilation size. Measure all three before building polarization on top.

Give an implementer this index, the [validation contract](validation.md), [reference notes](references.md) and **one numbered document**. Follow AGENTS.md. Describe the proposed changes and obtain approval before writing code. Each numbered subsection inside a task can be a separate review. Keep changes small, document each public function and nontrivial algorithm, and leave unrelated API names for later. Return changed files, test commands and results, benchmark records, outstanding failures and the next unblocked task. Mark unavailable evidence pending.

| Step and handoff | Needs | Deliverable |
|---|---|---|
| [00 Reference harness](00-reference.md) | — | Versioned contracts and baselines |
| [01 Layout](01-layout.md) | 00 | Alm indexing and ring descriptors |
| [02 Longitude](02-longitude.md) | 01 | Exact per-ring Fourier operators |
| [03 Latitude](03-latitude.md) | 01 | Stable scalar Legendre operators |
| [04 Scalar SHT](04-scalar.md) | 02, 03 | Compose the best verified stage implementations |
| [05 Scaling](05-scaling.md) | 02, 03 for stages, 04 for final comparison | Stage optimization, bounded memory, compile cost and GPU evidence |
| [06 Spin](06-spin.md) | 04, 05 for scale | Polarization, spin and derivatives |
| [07 Analysis](07-analysis.md) | 04, 06 for polarization | Weights, iterations, masks and LSQR |
| [08 Pixels](08-pixels.md) | 01 | Angles, vectors, ordering and interpolation |
| [09 Maps and regions](09-maps.md) | 08 | Queries, resolution changes and map utilities |
| [10 Spectra](10-spectra.md) | 06, 07, 08 | Spectra, beams, smoothing and simulations |
| [11 Rotation](11-rotation.md) | 06, 08 | Coordinates, maps and alms |
| [12 Files](12-files.md) | 01, 08 | FITS compatibility |
| [13 Release](13-release.md) | All | Cross-package qualification |

Steps 02 and 03 are independent. Start 08 alongside them. If GPU access is pending, continue correctness work after the CPU scaling check and keep the GPU gate open. The first science milestone is scalar parity at step 04, then weighted T/Q/U analysis at 07. Public parity requires 13.

## Shared design decisions

- Separate Python validation and host data access from pure JAX kernels. Keep NumPy/SciPy, healpy, DUCC and native HEALPix libraries out of device computation. Use established host libraries for FITS and metadata. No callbacks or hidden transfers in compiled transforms.
- Use static geometry, band limits, spin, ordering and shape-changing flags. Pass maps, coefficients, tables and weights as device arrays. Cache bounded plans by geometry, precision and device. Avoid embedding sky-sized constants in compiled programs. Internal axes end in component then pixel or coefficient. Preserve each public function's actual scalar, sequence and component conventions at the boundary.
- Target float64/complex128 and safe 64-bit indices for parity. Require callers to enable JAX x64 before tracing where needed. Never silently narrow or mutate global JAX settings at import. Qualify lower precision separately.
- Support eager use, JIT and batching for fixed-shape numerical kernels. Test gradients of continuous operations. Keep variable-length results, file operations and Python exceptions at the host boundary. Document differences for mutation, masked arrays and random state. A function with an unresolved observable difference remains partial.
- Maintain a compatibility ledger from step 00. Include public submodules and keyword behavior. Never install a shadow package named healpy or use the reference packages as production fallbacks.
