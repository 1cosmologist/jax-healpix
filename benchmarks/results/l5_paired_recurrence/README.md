# L5 two-degree recurrence

The [derivation](../../../docs/paired-recurrence.md) and
[independent test reference](../../../tests/test_paired_recurrence.py) cover
the shared parity basis, transformed coefficients, equator, tail rules and
exact transpose. Fourteen tiny matrix tests and the degree-2700 order-400
turning-point test passed. A separate degree-3071 near-pole test is marked
expected failure because it exceeds the required relative-L2 gate.
The full x64 suite passed 237 tests with one expected failure.

The [recorded fixture](nearpole.json) uses a single `(l,m)=(3071,0)` mode at
colatitudes `0`, `1e-8`, `1e-7`, `1e-6`, `0.01` and `pi/2`. Against DUCC,
the two-degree FP64 reference has relative L2 error 2.015e-10 and
peak-scaled maximum error 2.919e-10; the required bounds are 1e-10 and
1e-9, respectively. The worst absolute error is 6.454e-9 at theta=1e-6.
The existing one-degree JAX path also exceeds the relative-L2 gate on this
fixture: 1.993e-10, with peak-scaled maximum 2.958e-10. This is a single CPU
accuracy probe, not a performance benchmark or public healpy comparison.

Reproduce in the prescribed conda environment:

```sh
export JAX_ENABLE_X64=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD/src"
PYTHON=/Users/shamik/opt/cmbenv/mac-0.0.1/conda/bin/python
"$PYTHON" -m pytest -q -p no:cacheprovider tests/test_paired_recurrence.py
"$PYTHON" benchmarks/paired_recurrence_diagnostic.py --output /private/tmp/paired-nearpole.json
```

Decision: the algebra and small matrices are verified, but the required
high-degree accuracy gate is not met. Keep the one-degree production path;
L6 is skipped because its L5 prerequisite did not pass. The near-pole
limitation in the existing path remains open for a separate follow-up.
