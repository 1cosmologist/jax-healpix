# Longitude transform contract

The internal functions in `jax_healpix._longitude` transform real RING maps
to nonnegative Fourier modes and back. They use the [ring geometry](layout.md)
without modifying it. They are building blocks for scalar spherical harmonic
transforms; they are not healpy public APIs and do not apply pixel-area or
quadrature weights.

`map_to_modes(sky, nside, mmax)` accepts a real floating-point array with shape
`(..., 12*nside**2)` and returns complex modes with shape
`(..., 4*nside-1, mmax+1)`. `modes_to_map(modes, nside)` performs the reverse
operation with the same leading batch axes. The imaginary part of the zero
order is ignored. FP32 and FP64 maps use complex64 and complex128 modes,
respectively. NSIDE and mmax must be static for JIT, and JAX x64 must be
enabled before calling either function.

For a ring of length n with first longitude phi0, the forward mode is
`sum_j sky[j] * exp(-i*m*(phi0 + 2*pi*j/n))`. Synthesis is the real zero
mode plus twice the real part of the sum over positive orders. Consequently,
the operators are adjoints under the ordinary real map inner product and a
real mode inner product weighted by one for m=0 and two for m>0. They are not
generally inverses: HEALPix rings sample different numbers of longitudes and
orders above a ring's Nyquist frequency alias.

Equal-length equatorial rings are transformed together. Polar rings of equal
length in opposite hemispheres are paired; each pair uses its exact FFT length.
Positive and negative orders accumulate into their aliased bins before the
inverse FFT, including collisions at DC and Nyquist. The current Python loop
specializes every polar length during tracing, so compilation cost grows with
NSIDE. This is a correctness-first implementation for small geometries; step
05 must address scalable batching and qualify memory and GPU behavior.

The independent test oracle uses direct sums and DUCC's `map2leg` and
`leg2map`. The [benchmark instructions](../benchmarks/README.md) describe
separate equator, caps and full-map measurements; they do not establish
end-to-end healpy performance.
