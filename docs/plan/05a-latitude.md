# Latitude optimization tasks

Read [05](05-scaling.md) for P0, acceptance checks and handoff instructions.
Work on one heading per change. Use the [operator contract](../latitude.md),
[current kernel](../../src/jax_healpix/_latitude.py),
[tests](../../tests/test_latitude.py) and [benchmark](../../benchmarks/latitude.py).
The reference formulas are in [03](03-latitude.md). For comparison, DUCC
0.37.1's `src/ducc0/sht/sht.cc` contains ring pairing, per-order preparation,
`iter_to_ieee` and scalar inner kernels. See [source provenance](references.md).
Derive the math independently and keep the runtime JAX native.

The input has packed complex128 coefficients with arbitrary leading batch
axes. Modes end in (ring, m). Preserve complex m=0 here. All changes need
both synthesis and its unweighted transpose. Keep arbitrary colatitudes,
truncated M, JIT, batching, gradients and NaN isolation across orders.

## L1 Pair the hemispheres

**Why** — At fixed m, the value at π−θ differs by (−1)^(ℓ+m). The current
kernel repeats the same recurrence on both hemispheres. A complete HEALPix
grid needs only 2N distinct evaluations across 4N−1 rings.

1. Add an internal path for explicitly known HEALPix geometry. Pair zero-based
   ring r with 4N−2−r. Ring 2N−1 is the equator. Keep arbitrary theta on
   the general path, including independently perturbed symmetric angles for
   differentiation. Length alone cannot identify a symmetric grid.
2. Keep the existing scaled recurrence. Accumulate contributions into E and
   O according to even or odd ℓ−m. Return E+O north and E−O south in original
   ring order. Emit the equatorial even contribution once.
3. For transpose, use north+south for even terms and north−south for odd
   terms. Pass the equator once for even terms and zero for odd terms.
   Do not halve the sums. Mask padded lanes before reductions.
4. Compare to the general path and DUCC with single even and odd modes,
   north-only and south-only impulses, equator-only input, N=1, odd limits,
   batches and incomplete tiles. Test the complex adjoint and the general
   angle derivative. Benchmark both paths on identical HEALPix angles.

**Exit** — Verify the reduced ring count and record the cost of the second
accumulator and reconstruction. Keep the recurrence unchanged in this task.

## L2 Traverse order blocks

**Why** — A rectangular scan visits (L+1)(M+1) degree/order positions.
Only (M+1)(L+1)−M(M+1)/2 are valid. At M=L almost half the positions
are inactive. The gain shrinks at small M. Earlier per-order looping was
slow, so retain parallel work within each block.

1. Write a small coverage test for the schedule. For a block beginning at
   m₀ with width B, use lanes m=m₀+j and step k=ℓ−m from 0 through L−m₀.
   Exclude m>M and m+k>L. Every valid pair must appear exactly once.
   Packed index is m(2L+1−m)/2 + ℓ using integer arithmetic.
2. Generate the scaled diagonal seeds once per ring tile with the existing
   diagonal scan. Slice seeds by order block. Avoid regenerating all lower
   orders for every block. Vectorize across rings and B orders. Carry only
   adjacent degree states, scales and local accumulators.
3. Use compiled control flow. One option is a static outer scan over blocks
   with a static scan over degree chunks and a scalar conditional bypassing
   wholly inactive chunks. A masked full rectangle alone saves no arithmetic.
   Avoid tracing one body per m. Dynamic loop bounds can break reverse mode.
   Check gradients before adopting them.
4. Load contiguous degree runs per order where practical. Use finite dummy
   inputs for invalid lanes before arithmetic and safe indices before any
   gather. Reduce transpose contributions across rings into valid packed
   slices. Avoid a full packed scratch array for every order block.
5. Compare B choices on M=0, M near L/2 and M=L, with both ragged final
   blocks and exact multiples. Include the existing nonfinite isolation test.
   Count executed chunks, padding, temporary bytes and compiled program size.

**Exit** — Demonstrate skipped work in the compiled schedule and report
both timing and memory. Retain the rectangular control for comparison.

## L3 Reuse coefficients

**Why** — The normalized recurrence coefficients depend only on ℓ and m.
Computing them inside each ring tile repeats divisions and square roots.
A large table can also cost more bandwidth than recomputation.

1. For ℓ≥m+2 use A from [03](03-latitude.md). Prepare A and 1/A(ℓ−1,m)
   in the accepted traversal order. Keep the same arithmetic grouping
   initially. Treat diagonal and first off-diagonal factors separately.
   Never evaluate the singular ℓ=m formula.
2. Compare calculation once per call with a reusable plan passed as device
   arrays. Key any bounded cache by limits, layout, dtype and device.
   Keep theta-dependent values differentiable. Avoid embedding large
   constants or retaining tracers. One packed FP64 table at L=M=1535
   takes 9,443,328 bytes. Never store a ring × degree × order table.
3. Check coefficients against direct scalar evaluation at boundaries and
   random interior indices. Vary M and reuse the plan on changed data.
   Inspect optimized HLO for remaining square roots in the degree loop.

**Exit** — Report construction time, bytes per table, reuse count needed to
break even and warm timings. Keep on-demand computation if it wins.

## L4 Separate scaling paths

**Why** — A tiny diagonal can grow into a significant harmonic. The current
kernel correctly preserves it, but calls general ldexp at every step even
when the shared exponent is zero.

1. Start with the existing scaled representation and thresholds. For an
   entire active block with zero exponents after rescaling, contract the
   stored values directly. Otherwise use the original recovery path.
   Use a scalar compiled conditional. Elementwise selection or batching a
   conditional can execute both branches. Inspect the optimized program.
2. Test that change alone. Only then consider a separate follow-up to bypass
   rescaling checks over several degrees. Derive bounds for both consecutive
   states and intermediate products throughout the chunk. A single
   representable value cannot establish safety. If bounds are uncertain,
   retain per-step checks and the scaled fallback. Keep exact binary factors.
3. Test threshold crossings in both directions, zeros, poles, mixed blocks,
   near-turning points and both gradients. Run
   `test_tiny_seed_recovery_high_degree` at L=2700, M=400, θ=0.15 and its
   reflection, plus `test_nside1024_selected_rings`. Check intermediate
   states against the scaled reference when failures occur.

**Exit** — Record fast-path frequency in a separate diagnostic run and time
without instrumentation. Reject loss of recoverable contributions. Do not
introduce polar skipping as part of scaling.

## L5 Derive the paired recurrence

**Why** — DUCC advances two degrees per scalar recurrence step and transforms
the coefficients correspondingly. Simply increasing the stride drops half
the harmonics. Isolate the algebra before changing the production loop.

1. At fixed m write x=cos θ and pℓ=λℓm. Define
   εℓ=√((ℓ²−m²)/(4ℓ²−1)) for ℓ>m and εm=0. From [03](03-latitude.md)
   obtain x pℓ = εℓ₊₁ pℓ₊₁ + εℓ pℓ₋₁. Take p below m as zero.
2. Apply the identity twice. Verify the following identity for ℓ=m,m+2,…,
   omitting the lower term at ℓ=m.

   x² pℓ = εℓ₊₁ εℓ₊₂ pℓ₊₂ + (εℓ₊₁²+εℓ²) pℓ + εℓ εℓ₋₁ pℓ₋₂.

   Solve for pℓ₊₂. This gives a same-parity recurrence. A unit coefficient
   on the previous state requires a further normalization. Document any
   such normalization, its inverse and scaling bounds.
3. Use a shared basis for both parities. Here even means ℓ−m even. Define
   qℓ by pℓ₊₁=x qℓ for even ℓ. Seed qₘ=pₘ/εₘ₊₁ and use step 2 at index
   ℓ+1 to advance q by two. Cancel x algebraically, never divide by x
   numerically. This polynomial identity extends through the equator.
   Then pℓ=εℓ₊₁ qℓ + εℓ qℓ₋₂, with the missing lower term zero.
   Thus the even accumulator multiplies qℓ by
   εℓ₊₁ aℓ + εℓ₊₂ aℓ₊₂ and the odd accumulator by aℓ₊₁. Treat absent
   alms as zero. Multiply the odd sum by x before hemisphere reconstruction.
   For transpose multiply the odd ring input by x before reducing and
   distribute each even reduction to the two valid alm slots with the
   same factors. Include any additional basis normalization in both paths.
4. Build tiny explicit basis matrices in tests. Compare columns with SciPy
   and [03](03-latitude.md), then verify the transpose against the matrix.
   Cover L=m, L=m+1, both tail parities, equator, near poles, random complex
   inputs and high-degree cancellation. Document the derivation and errors.

**Exit** — Deliver a tested identity and coefficient transform with boundary
rules. If conditioning or scaling fails, retain the one-degree recurrence
and record the failing fixture. No production switch in L5.

## L6 Benchmark the paired recurrence

1. Implement only the validated L5 variant behind the internal comparison
   path. Reuse the accepted order schedule and stable scaling. Precompute
   degree factors and handle absent tail coefficients without invalid reads.
2. Contract immediately into parity accumulators. Apply the exact transpose
   of each preprocessing and reconstruction step in reverse order. Include
   preprocessing and postprocessing in timings.
3. Compare the full L4 accuracy matrix, including M<L, poles and the L=3071
   selected rings. Inspect cancellation near |x|=1, where rounding x²
   can dominate. Evaluate (1−sin θ)(1+sin θ) there as a separate experiment
   if errors warrant it. Retain FP64 throughout.

**Exit** — Compare degree iterations, total execution, errors by latitude
and order, compile size and memory against the best single-degree path.
Keep the simpler path if savings disappear after preprocessing.

## L7 Profile the remaining gap

1. Profile the accepted kernel. Separate recurrence, coefficient loads,
   reductions, packed writes and launch overhead. Inspect copies and buffer
   sizes. For reverse mode check whether intermediates scale cubically.
2. Select one measured bottleneck per follow-up. Examples include adjusting
   ring or order width, a small fixed unroll, or accumulating transpose
   slices directly. Change one parameter at a time and repeat P0 controls.
3. If recurrence history dominates gradients, compare checkpointing with a
   separately validated transpose for the linear input. Keep derivatives
   with respect to theta. If GPU profiles still show excessive launches or
   state traffic, evaluate a fused Pallas kernel only on a supported FP64
   backend, behind the same interface with portable JAX fallback.
4. Defer polar skipping unless a separate analysis bounds total omitted
   contributions for both directions and input scales. Compare skipping
   enabled and disabled, especially near turning points. Keep it off when
   the bound or accuracy evidence is missing.

**Exit** — Hand 04 the selected implementation, plan signature, fallback
conditions, tested shapes and unresolved costs. Continue with F1.
