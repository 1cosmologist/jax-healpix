# Two-degree scalar recurrence experiment

This is an independently checked identity, not a production kernel. Let
`p_l` be the normalized latitude basis for fixed order `m`, `x = cos(theta)`,
and `epsilon_l = sqrt((l^2-m^2)/(4l^2-1))` for `l>m`, with `epsilon_m=0`.
The one-degree recurrence gives

```text
x p_l = epsilon_(l+1) p_(l+1) + epsilon_l p_(l-1).
```

Apply it twice and omit the lower term at `l=m`:

```text
x^2 p_l = epsilon_(l+1) epsilon_(l+2) p_(l+2)
          + (epsilon_(l+1)^2 + epsilon_l^2) p_l
          + epsilon_l epsilon_(l-1) p_(l-2).
```

For even `l-m`, define `q_l` by the polynomial identity `p_(l+1)=x q_l`.
The seed is `q_m=p_m/epsilon_(m+1)`, and the lower state `q_(m-2)` is zero.
Applying the two-degree identity to `p_(l+1)` and cancelling `x` as a
polynomial factor, not by numerical division, gives

```text
q_(l+2) = [(x^2 - epsilon_(l+2)^2 - epsilon_(l+1)^2) q_l
           - epsilon_(l+1) epsilon_l q_(l-2)]
          / [epsilon_(l+2) epsilon_(l+3)].
```

The identity extends to the equator. The original basis is recovered by
`p_l = epsilon_(l+1) q_l + epsilon_l q_(l-2)` for even `l-m`, and
`p_(l+1)=x q_l` for odd `l+1-m`. This uses no normalization making the
previous-state coefficient unity. The test reference keeps adjacent `q`
states on a shared binary scale and adjusts that scale by exact factors
`2^256` when their largest magnitude crosses `2^±256`. The diagonal seed
uses the same scaled representation. `q_m` scales `p_m` by
`1/epsilon_(m+1)=sqrt(2m+3)`; the inverse is multiplication by that epsilon.
These thresholds prevent the tested tiny seed from underflowing, but are not
a proof of global conditioning or a bound on accumulated rounding error.

For even `l-m`, put absent coefficients outside `[m,L]` equal to zero. The
even sum multiplies `q_l` by `epsilon_(l+1) a_l + epsilon_(l+2) a_(l+2)`;
the odd sum multiplies `q_l` by `a_(l+1)` and then by `x`. North/south
reconstruction is even plus/minus odd; the equator uses the even sum once.
For the transpose, form north+south for even and `x*(north−south)` for odd,
include the equator once in the even input, reduce against each `q_l`, and
distribute each even reduction to `a_l` and `a_(l+2)` with the same epsilon
factors. The odd reduction goes to `a_(l+1)`. There is no factor of half.

Tiny explicit basis matrices and the transformed synthesis and transpose
match SciPy, including both tail parities, the equator, poles and complex
inputs. The scaled degree-2700, order-400 turning-point fixture also agrees
with DUCC. A degree-3071, order-0 single mode evaluated at very small angles
exceeds the required relative-L2 accuracy gate: the two-degree reference
gave 2.02e-10 versus the 1e-10 limit. The existing one-degree JAX path also
gave 1.99e-10 for this fixture, so this is an existing near-pole limitation
as well as a blocker for qualifying the new recurrence. See the reproducible
[diagnostic record](../benchmarks/results/l5_paired_recurrence/README.md).
The L5 numerical gate is not met; retain the one-degree path and skip L6.
