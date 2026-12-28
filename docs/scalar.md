# Scalar RING transforms

`alm2map(alms, nside, lmax=None, mmax=None, ...)` synthesizes an FP64 RING
map from m-major packed coefficients. `map2alm(maps, lmax=None, mmax=None,
iter=0, ...)` computes uniform, uniterated analysis. These functions require
JAX x64 and return JAX arrays. Resolution and band limits must be static
under JIT; input values may be traced and differentiated. A two-dimensional
input with `pol=False` contains independent scalar fields. Polarized
components are not yet supported. Input arrays are not modified.

The public analysis signature retains healpy's default `iter=3`; explicitly
pass `iter=0` until iterative analysis is implemented. Masked arrays are
rejected. Maps must not contain healpy's UNSEEN sentinel: it is not detected
or replaced, including under JIT. Extra ring or pixel weights, galactic cuts,
pixel windows and smoothing are not implemented. These requested options
raise `NotImplementedError`. The deprecated `verbose` argument is accepted
without healpy's deprecation warning. Exceptional input behavior is not fully
matched. Neither function downloads data or calls healpy or DUCC.

For synthesis, omitted or negative `lmax` infers a full-order packed layout,
as in healpy; in that case the supplied `mmax` is ignored. With an explicit
`lmax`, a negative or out-of-range `mmax` selects full order. For analysis,
the default `lmax` is `3*nside-1` and default `mmax` is `lmax`. The imaginary
part of m=0 does not contribute to the real map.

Internally, `_scalar_synthesis` composes the paired latitude recurrence and
longitude synthesis. `_scalar_adjoint` composes real-FFT longitude analysis
with the paired latitude transpose. Both are unweighted. Their real inner
products use packed-alm weight one for m=0 and two for m>0; public analysis
multiplies the adjoint once by `4*pi/(12*nside**2)`. Independent private
options expose the existing order-block and reusable phase-table experiments;
there is no implicit phase cache. Arbitrary-angle latitude operators remain
available for independent angle derivatives.

For a single CPU synthesis at NSIDE 128 with L=M=383, the public function
selects the 128-order blocked path with conditional scale recovery. Other
workloads and analysis use the paired rectangular control. Dispatch follows
the execution platform under JIT; it does not assume the default backend is
the input device.

The [tracker](plan/tracker.md) links correctness and performance evidence and
records outstanding qualification. These first transforms do not establish
GPU performance or full healpy compatibility.

For the extended small-resolution matrix, run
`tools/validate_scalar_grid.py --nside N --output PATH` in the documented
conda environment with x64 enabled. It compares both compiled directions to
healpy at L in `{0, 1, 2*N, 3*N-1}` and M in `{0, floor(L/2), L}`, removing
duplicate limits. Run NSIDE 1, 2, 4, 5, 8 and 16 in separate processes;
NSIDE 3 is intentionally excluded.
