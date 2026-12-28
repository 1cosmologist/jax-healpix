# 02 · Exact longitude transforms

The initial implementation is the accuracy reference. For the next work use
the [priority queue](05-scaling.md) and [longitude tasks](05b-longitude.md).
Keep the [operator contract](../longitude.md) fixed across implementations.

**Needs 01.** Deliver internal map-to-mode and mode-to-map kernels with final axes ring and nonnegative m. No quadrature weights here.

1. For a ring of length n use the unnormalized forward DFT at bin m modulo n times exp(−i m φ₀). For the reverse apply the opposite phase, accumulate signed modes into bins modulo n, and compensate inverse FFT normalization. Include negative modes by conjugation for a real field. Count m=0 once. Preserve collisions, including Nyquist.
2. Start with a batched FFT for equal-length equatorial rings and an exact small polar implementation. Keep a direct DFT oracle only in tests. Padding samples to a longer FFT changes the frequency grid. Use 05 for scalable polar batching.

**Tests and exit** — Compare against direct sums and DUCC map2leg and leg2map independently. Use impulses at first and last pixels, DC, alternating samples, sine/cosine waves, shifted rings and m above n and n/2. Include colliding frequencies with different phases. Check the packed-real adjoint identity, JIT and batch behavior. Time both DUCC stages separately for equator and caps. Report compilation growth with N for 05. Pass small FP64 gates before integration.
