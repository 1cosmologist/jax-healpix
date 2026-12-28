# Longitude optimization tasks

Read [05](05-scaling.md) for P0, acceptance checks and handoff instructions.
Take one heading per change. Use the [operator contract](../longitude.md),
[current kernel](../../src/jax_healpix/_longitude.py),
[tests](../../tests/test_longitude.py) and [benchmark](../../benchmarks/longitude.py).
Preserve static NSIDE and M, leading batches, FP32 and FP64 paths, RING
ordering and the packed-real adjoint. No quadrature weights enter this stage.

For a ring of length n with first longitude φ₀, the forward transform
samples the unnormalized DFT at m modulo n and multiplies by exp(−i m φ₀).
Synthesis applies the opposite phase before summing collisions. Never reduce
m modulo n in the phase. Two orders at the same bin can have different phases.

## F1 Use real FFTs

**Why** — The current equal-length kernels transform real samples through
full complex spectra. Hermitian symmetry lets us store only floor(n/2)+1
bins. Keep the current ring grouping so this measures FFT changes alone.

1. Replace the forward FFT with rfft. For each m set k=m mod n and
   h=min(k,n−k). Gather bin h, conjugate when k>n/2, then apply the phase
   based on the original m. Test this direction independently.
2. For synthesis start with real(modes[...,0]) once at DC. For each
   positive m let z be the phased mode. Add z to h for 0<k<n/2 and
   conjugate(z) for k>n/2. At k=0 or 2k=n add 2 real(z) because the two
   signed orders coincide. Accumulate all collisions. Avoid overwriting
   earlier contributions and avoid doubling ordinary bins.
3. Call irfft with explicit length n and compensate its normalization
   exactly once. Check that m=0 ignores its imaginary part and that
   positive multiples of n still contribute both signs.
4. Run direct sums, DUCC, impulses at both endpoints, alternating samples,
   shifted rings, M=0, M=n/2, M>2n, complex collisions and the packed-real
   dot test. Exercise JIT, JVP/VJP, FP32 and FP64. Check both hemispheres.

**Exit** — Compare spectrum bytes, compile cost and warm times for equator,
caps and full maps separately. Pick the better verified method per direction.

## F2 Reuse geometry

**Why** — Ring lengths, starts, bin indices, conjugation masks and phases
are input independent. Some may already be folded by XLA. Verify any benefit
before paying for a cache.

1. Inspect optimized HLO and time repeated same-shape calls. Identify
   remaining geometry, trigonometry, indexing and scatter costs. Start
   with the largest measured cost.
2. Prepare a compact immutable plan. Share phase rows for identical starts
   in longitude, including the two equatorial offsets and matching cap
   pairs. Use conjugation for the opposite phase. Preserve the original
   order in phase evaluation and verify the result dtype.
3. Pass arrays as device arguments. Keep shapes static and any host cache
   bounded by bytes or entry count, keyed by geometry, M, precision, method
   and device. Test invalidation and alternating plans. Avoid caching traced
   values or building dense ring × order × bin tables.
4. Test two different maps and two different mode arrays through the same
   plan. Vary NSIDE, M, precision and leading batch dimensions. Verify phase
   signs on shifted rings and check whether an executable is reused.

**Exit** — Report setup, transfer, resident bytes, compilation and per-call
times. Calculate the reuse count that repays setup from measured savings.
If there are no savings, retain only demonstrably useful plan components.

## F3 Verify one Bluestein transform

**Why** — Equal-length batching alone leaves N−1 distinct polar FFT
lengths. A longer zero-padded sample FFT changes the frequencies. Bluestein
pads a convolution while retaining each ring's original frequency grid.

1. Implement a single-ring test candidate. For forward DFT indices j,k
   from 0 to n−1 use c(j)=exp(−iπj²/n). The identity
   2jk=j²+k²−(k−j)² gives the DFT as c(k) times the convolution of
   x(j)c(j) with conjugate(c(k−j)). Reduce squared integer indices modulo
   2n before conversion to FP64 to limit phase error. Ensure adequate
   integer width.
2. Choose a convenient FFT length P≥2n−1. Zero-pad the first array to P.
   Store the convolution kernel at indices 0 through n−1 and its negative
   lags at P−j for j=1,…,n−1. Leave the middle zero. Precompute its FFT.
   Apply FFT, multiply, normalized inverse FFT, take the first n samples
   and multiply by c(k). There is no extra factor P.
3. For the unnormalized inverse use conjugate(DFT(conjugate(input))).
   Reconstruct a full Hermitian spectrum if using F1 half bins. Keep ring
   phase, alias folding and real output outside the DFT. Check normalization
   against the direct oracle before any round trip.
4. Compare impulse, DC, random complex and real inputs at n=4, 12, 20,
   28, 44 and larger 4r with prime r. Include bucket boundaries and two
   valid P values for the same n. These are ring lengths, independent of
   the excluded NSIDE 3. Check both signs, shifted phases and high aliases.

**Exit** — Hand off an accurate single-ring convolution and tested chirp
layout. If the numerical gates fail, retain exact-length transforms and
record the worst ring and frequency.

## F4 Batch the caps

**Why** — A few static convolution lengths can bound compilation growth.
Extra complex FFTs, padding and gathers can increase warm latency. Preserve
the fast equatorial batch and measure this tradeoff explicitly.

1. Group each polar pair by the next power of two P≥2n−1. Retain each
   ring's own n, chirp, phase and start. Store the kernel FFT once per
   length. Use a bounded number of static bucket bodies, with batched
   rows or fixed row chunks inside each. Avoid tracing one body per ring.
2. Gather valid samples via safe indices and zero padded lanes. Apply F3
   across each bucket. For analysis gather frequencies modulo n. For
   synthesis fold aliases modulo n before convolution. Never use P for
   either modulo. Scatter only valid results to their original RING slots.
3. Test empty caps at N=1, one pair, partial chunks, unequal buckets,
   non-power-of-two geometries, batches and repeated inputs. Compare both
   directions against the exact implementation and DUCC. Check the adjoint,
   gradients and error by ring. Keep regional wrappers aligned with the
   actual production candidate.
4. At increasing N record distinct FFT shapes, program size, compilation,
   first execution, warm median and p95, padded samples, peak memory and
   transfers. Count FFT shapes separately from executable compilations.
   Check that total plan and scratch storage stay O(N²) for M proportional
   to N. Compare exact, bucketed and, only if warranted, a hybrid cutoff.
5. Compare total cost for R calls as setup + lowering + compilation +
   R × warm time, accounting separately for first-call overhead and host
   transfers. Report the crossover if one method compiles faster but runs
   slower. Repeat close cases in fresh processes.

**Exit** — Record the selected method by backend and direction, supported
sizes, numerical evidence and fallback. Leave exact lengths as the default
where they win. Proceed to [04](04-scalar.md) with the accepted latitude
and longitude contracts, then return to [Q1](05-scaling.md#q1-qualify-the-composed-transform).
