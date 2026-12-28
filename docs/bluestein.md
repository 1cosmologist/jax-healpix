# Single-ring Bluestein transform

The internal `_bluestein` experiment computes an unnormalized length-`n`
DFT without changing its frequency grid. With
`c(j) = exp(-i*pi*j*j/n)`, the identity `2*j*k = j*j + k*k - (k-j)*(k-j)`
rewrites each output as `c(k)` times the convolution of `x(j)*c(j)` with
`conj(c(k-j))`. The convolution uses a length `P >= 2*n-1` FFT. Its kernel
contains positive lags at `0..n-1` and negative lag `-j` at `P-j`; the
middle is zero. The inverse convolution FFT supplies its own normalization,
so no additional factor of `P` is applied.

`_make_bluestein_plan(n, P, dtype)` prepares the chirp and the kernel FFT.
Squared indices are reduced modulo `2*n` in int64 before conversion to the
requested real dtype; the input length is limited so the square cannot
overflow. `_bluestein_dft(samples, chirp, kernel_spectrum, inverse=False)`
accepts dynamic plan arrays and arbitrary leading batch axes. Setting
`inverse=True` uses `conj(DFT(conj(samples)))` and therefore returns the
unnormalized positive-sign DFT. The input precision and plan dtype must match.

The experiment does not alter the production longitude operators. Ring
phases and alias folding remain outside the DFT, with aliases reduced modulo
the original `n` rather than `P`. Numerical evidence and the F3 decision are
recorded in [benchmarks](../benchmarks/results/f3_bluestein/README.md).
