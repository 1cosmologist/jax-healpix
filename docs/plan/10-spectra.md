# 10 · Spectra, filtering and simulation

**Needs 06, 07 and 08.** Use test_sphtfunc.py and test_cookbook.py. Review each numbered group separately.

1. Implement almxfl, alm2cl and anafast. For each degree sum the real cross-product with m=0 counted once and positive m twice, divided by 2ℓ+1. Preserve truncated M, nspec, alm returns, cross-map ordering and T/E/B spectrum order. Check isolated modes, asymmetric cross-spectra, masks, zero fields and independent scalar stacks. Compare end to end with healpy, including its defaults.
2. Add gauss_beam, bl2beam, beam2bl, blm_gauss and pixwin. Load validated local tables on host. Implement smoothalm and smoothing and complete alm2map beam and window flags. Check analytic Gaussian transfer, sigma versus fwhm, short filters, T/P windows, zero width, mask restoration, NESTED maps and inplace behavior. Compare composing operators with the wrappers.
3. Implement synalm and synfast with per-degree covariance factors, real m=0 draws and half variance per positive-m real component. Test both spectrum order conventions, missing spectra, rank-deficient covariances, invalid inputs and alm returns. Use explicit JAX keys internally. Probe healpy seed behavior separately and document any wrapper divergence.

**Exit** — Compare fixed Gaussian inputs where possible. For distinct RNG algorithms use reproducible ensembles and compare means, auto- and cross-spectra against analytic sampling uncertainty. For full-sky Gaussian draws use variance (Cxx Cyy + Cxy²)/[(2ℓ+1) × realizations] for the mean cross-spectrum. Preselect bins and a multiple-testing threshold. Test JIT and gradients of deterministic filters. Benchmark each healpy group including full anafast, smoothing and synfast pipelines.
