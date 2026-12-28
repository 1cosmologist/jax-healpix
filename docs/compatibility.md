# healpy 1.18.1 compatibility inventory

This is an initial inventory, not a claim of implemented compatibility. The
initial reference is the installed healpy 1.18.1 under the conda environment
in [references](plan/references.md). Top-level names come from `dir(healpy)`
with Matplotlib installed. Documented submodule names come from autosummary
entries in the healpy 1.18.1 release documentation. Public `Alm` and `Rotator`
members are also listed. A top-level alias and its documented submodule entry
are intentionally separate.

Signatures and defaults are from `inspect.signature` on the installed object;
`unavailable` means introspection did not expose a signature, not that there
are no arguments. All exceptions, data requirements, mutation, shapes, dtypes,
warnings, and alias/deprecation behavior are **pending** executable probes
unless explicitly recorded below. The owner column names the intended roadmap
step and future healpy-style test module(s); it does not assert tests exist.
`pending` means unimplemented and unverified. `partial` means an implementation
exists but does not yet satisfy the complete reference contract. `excluded` is
display-only and outside project scope. Namespace review also covers incidental imports.
The companion [static contract evidence](reference_contract_evidence.json)
records signatures, alias identities, source locations, syntactic `raise`
expressions, assertions, parameter writes, possible I/O and warning calls,
deprecation decorators and relevant argument names when introspection permits. These
are review leads, not complete exception, data-access or mutation contracts:
errors may be delegated or caught, and an argument name does not establish
whether a call mutates or reads a file. Regenerate the snapshot with
`python tools/audit_reference.py --source-root /path/to/healpy-1.18.1` in the
reference environment after extracting the matching source distribution.

The installed `disable_warnings` and `enable_warnings` are deprecated since
1.15.0 and do nothing according to their installed source. The 1.18.1 Python
source also marks the `verbose` keyword deprecated since 1.15.0 on `map2alm`,
`alm2map`, `synalm`, `synfast`, `smoothalm`, `smoothing`, `remove_dipole`,
`remove_monopole`, `read_map` and `Rotator.rotate_map_alms`. Display helpers
have additional deprecated keywords. Deprecations in native code and other
aliases remain to be checked.

The executable probes in `tests/test_reference_sphtfunc.py` establish these
specific 1.18.1 behaviors; they do not certify the full contract of each API:

- `map2alm` defaults to three iterations. Uniform `iter=0` analysis equals the
  DUCC synthesis adjoint multiplied by pixel area. Scalar and T/Q/U component
  comparisons agree at the tested NSIDE 2 geometry.
- `alm2map_spin` and `map2alm_spin` at spin zero return the negative of the
  corresponding scalar transform for each component.
- For `map2alm`, UNSEEN values and masked values filled with UNSEEN are treated
  as zero without modifying the tested input. An ordinary NumPy masked array
  with its default fill value is instead filled with that value: it is not
  equivalent to an UNSEEN-filled mask. Masks and data requirements for other
  calls remain pending.
- At L=3, `map2alm` raises `ValueError` for M=4 and M=-2, while `alm2map`
  accepts both and produces its full-M result. `alm2map([alm], ...)` raises
  `TypeError` for a single-element list, while `map2alm([map], ...)` returns a
  one-dimensional coefficient array. These observations do not generalize
  untested invalid arguments or output shapes.
- A previous probe found that `isnsideok(3)` accepts RING and rejects NESTED;
  `pix2ring` and scalar transforms agreed with DUCC, while `ringinfo` aborted
  with an uncaught native error. NSIDE 3 is excluded from the current tests at
  the user's request. For the tested power-of-two sizes, `ringinfo` starts
  agree with DUCC RING starts, although its installed docstring calls them NEST
  indices.
- The installed Python source computes `nside2npix` as `12*nside*nside`
  without validating NSIDE. `isnpixok` checks for an integral square root and
  consequently accepts zero. `Alm.getsize` treats M below zero or above L as
  the default full-M case, and `resize_alm` creates a copy, returning a list
  for a two-dimensional input. The targeted edge cases and mutation behavior
  are checked in `tests/test_reference_pixelfunc.py`.

## Step 01 candidate observations

The [layout implementation](layout.md) covers the step 01 inventory entries;
the rows remain partial until their full behavior and performance are qualified.
The test suite compares descriptors with DUCC and healpy, packed indices and
resizing with healpy, and tests JIT, batching, large indices, and resize
gradients. For NSIDE 32, 64, 128, 256 and 512, it compares `pix2ring` against
healpy for every pixel in both RING and NESTED order. It excludes NSIDE 3 as
requested. The following differences are known:

- Geometry, alm indices and resize return immutable JAX arrays and require JAX
  x64, while healpy returns NumPy arrays or scalar values. Host size/order
  metadata functions use Python and NumPy. They are not JIT kernels.
- `ringinfo` and `pix2ring` accept one-dimensional integer array-like inputs and
  check concrete ranges with `ValueError`; healpy expects NumPy arrays and has
  different behavior for invalid pixels. Traced inputs must already be valid.
- `Alm.getlm` raises `ValueError` for out-of-range indices, rather than the
  healpy assertion for indices above the layout; negative indices are rejected.
  JAX tracing cannot perform these value checks. `resize_alm` requires valid
  static order limits, whereas healpy's invalid-limit behavior differs.
- `pixelfunc.get_min_valid_nside` rejects nonpositive counts with `ValueError`;
  healpy's NumPy logarithm and integer conversion have different errors and
  warnings. Other unusual input types, exceptions and scalar dtypes are not
  fully audited. Integer pixel counts use an exact square check, and a
  large-layout inverse uses integer search; these can differ from healpy's
  floating-point approximations where those lose precision.
- GPU, qualified production threading, actual compilation counts and per-call
  peak memory have not been measured. See the [benchmark records](../benchmarks/README.md).

## Step 02 internal operators

The [longitude operators](longitude.md) implement internal unweighted Fourier
stages, not healpy public names. Their small-resolution FP64 outputs are checked
against direct sums and DUCC; FP32 is checked separately. The user
deferred the outstanding step 00 and 01 qualification while this work proceeds.
The F1 analysis path now defaults to a real FFT; synthesis retains the complex
FFT. Both preserve the documented stage contract on the tested cases. See the
[F1 evidence](../benchmarks/results/f1_real_fft/README.md) for accuracy and
CPU measurements; GPU and composed healpy behavior remain unqualified.
An optional internal F2 phase table reuses geometry without changing the tested
stage conventions; it is passed explicitly and is not an automatic cache.
The F3 Bluestein candidate is isolated from these operators: a strict
large-ring synthesis comparison also fails for the exact-FFT control. F4 was
skipped pending that numerical issue. See the [evidence](../benchmarks/results/f3_bluestein/README.md).

## Step 03 internal operators

The [latitude operators](latitude.md) are unweighted internal scalar stages,
not healpy public names. They require complex128 and JAX x64. Their phase and
packed layout are checked against SciPy and DUCC. Stage
performance and the remaining qualification limits are in the
[tracker](plan/tracker.md).

An arbitrary-angle single-mode diagnostic at degree 3071, order 0 found
relative L2 error 1.99e-10 against DUCC near the pole, above the 1e-10
qualification target. This does not establish an end-to-end healpy result;
the [fixture and two-degree experiment](../benchmarks/results/l5_paired_recurrence/README.md)
remain open for numerical follow-up.

## Step 04 scalar subset

The [scalar transforms](scalar.md) provide `alm2map` and uniform
`map2alm(iter=0)` in FP64 RING ordering, with independent scalar stacks when
`pol=False`. The public default `iter=3` is retained and raises until
iterations are implemented. Masked arrays are rejected; UNSEEN sentinel pixels
are not detected or replaced, so callers must supply unmasked values.
Polarization, smoothing, pixel windows, cuts and extra weights raise instead
of silently changing the requested operation. Outputs are immutable JAX arrays,
x64 is required, and the deprecated `verbose` argument does not warn. Other
exception and dtype behavior is not fully qualified. See the
[tracker](plan/tracker.md) for test and performance evidence.

## Step 08 pixel geometry

Pixel conversions, ordering, face coordinates, boundaries, neighbors and
interpolation are implemented with the [documented limitations](pixels.md):
JAX arrays and x64, static scalar NSIDE and flags, no traced value validation,
and no masked map support for reordering or interpolation. Exact `vec2pix`
boundary ties and zero-weight interpolation neighbors at pixel centers can
disagree with healpy; reference tests track both discrepancies. Multidimensional
`ang2vec` uses a final component axis instead of healpy's transpose. These
names remain partial pending broader compatibility and performance qualification.

| Reference name | Signature / kind | Owner (roadmap / tests) | Status |
|---|---|---|---|
| `healpy.Alm` | `()` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.Alm.getidx` | `(lmax, l, m)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.Alm.getlm` | `(lmax, i=None)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.Alm.getlmax` | `(s, mmax=None)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.Alm.getsize` | `(lmax, mmax=None)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.Rotator` | `(rot=None, coord=None, inv=None, deg=True, eulertype='ZYX')` | 11 / test_rotator | pending |
| `healpy.Rotator.ErrMessWrongPar` | `constant (str)` | 11 / test_rotator | pending |
| `healpy.Rotator.I` | `(self, *args, **kwds)` | 11 / test_rotator | pending |
| `healpy.Rotator.angle_ref` | `(self, *args, **kwds)` | 11 / test_rotator | pending |
| `healpy.Rotator.consistent` | `property` | 11 / test_rotator | pending |
| `healpy.Rotator.coordin` | `property` | 11 / test_rotator | pending |
| `healpy.Rotator.coordinstr` | `property` | 11 / test_rotator | pending |
| `healpy.Rotator.coordout` | `property` | 11 / test_rotator | pending |
| `healpy.Rotator.coordoutstr` | `property` | 11 / test_rotator | pending |
| `healpy.Rotator.coords` | `property` | 11 / test_rotator | pending |
| `healpy.Rotator.do_rot` | `(self, i)` | 11 / test_rotator | pending |
| `healpy.Rotator.get_inverse` | `(self)` | 11 / test_rotator | pending |
| `healpy.Rotator.mat` | `property` | 11 / test_rotator | pending |
| `healpy.Rotator.rotate_alm` | `(self, alm, lmax=None, mmax=None, inplace=False)` | 11 / test_rotator | pending |
| `healpy.Rotator.rotate_map_alms` | `(self, m, use_pixel_weights=True, lmax=None, mmax=None, datapath=None, verbose=None)` | 11 / test_rotator | pending |
| `healpy.Rotator.rotate_map_pixel` | `(self, m)` | 11 / test_rotator | pending |
| `healpy.Rotator.rots` | `property` | 11 / test_rotator | pending |
| `healpy.UNSEEN` | `constant (float)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.alm2cl` | `(alms1, alms2=None, lmax=None, mmax=None, lmax_out=None, nspec=None)` | 10 / test_sphtfunc | pending |
| `healpy.alm2map` | `(alms, nside, lmax=None, mmax=None, pixwin=False, fwhm=0.0, sigma=None, pol=True, inplace=False, verbose=True)` | 04 / test_sphtfunc | partial |
| `healpy.alm2map_der1` | `(alm, nside, lmax=None, mmax=None)` | 06 / test_spinfunc | pending |
| `healpy.alm2map_spin` | `(alms, nside, spin, lmax, mmax=None)` | 06 / test_spinfunc | pending |
| `healpy.almxfl` | `(alm, fl, mmax=None, inplace=False)` | 10 / test_sphtfunc | pending |
| `healpy.anafast` | `(map1, map2=None, nspec=None, lmax=None, mmax=None, iter=3, alm=False, pol=True, use_weights=False, datapath=None, gal_cut=0, use_pixel_weights=False)` | 10 / test_sphtfunc | pending |
| `healpy.ang2pix` | `(nside, theta, phi, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.ang2vec` | `(theta, phi, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.azeqview` | `(map=None, fig=None, rot=None, zat=None, coord=None, unit='', xsize=800, ysize=None, reso=1.5, lamb=False, half_sky=False, title=None, nest=False, remove_dip=False, remove_mono=False, gal_cut=0, min=None, max=None, flip='astro', format='%.3g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', norm=None, aspect=None, hold=False, sub=None, reuse_axes=False, margins=None, notext=False, return_projected_map=False, alpha=None)` | display | excluded |
| `healpy.beam2bl` | `(beam, theta, lmax)` | 10 / test_sphtfunc | pending |
| `healpy.bl2beam` | `(bl, theta)` | 10 / test_sphtfunc | pending |
| `healpy.blm_gauss` | `(fwhm, lmax, pol=False)` | 10 / test_sphtfunc | pending |
| `healpy.boundaries` | `(nside, pix, step=1, nest=False)` | 09 / test_pixelfunc, test_query | partial |
| `healpy.cartview` | `(map=None, fig=None, rot=None, zat=None, coord=None, unit='', xsize=800, ysize=None, lonra=None, latra=None, title='Cartesian view', nest=False, remove_dip=False, remove_mono=False, gal_cut=0, min=None, max=None, flip='astro', format='%.3g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', norm=None, aspect=None, hold=False, sub=None, reuse_axes=False, margins=None, notext=False, return_projected_map=False, alpha=None)` | display | excluded |
| `healpy.check_max_nside` | `(nside)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.cookbook` | `module` | 13 / namespace review | pending |
| `healpy.delgraticules` | `()` | display | excluded |
| `healpy.deprecated` | `(since, **kwargs)` | 13 / namespace review | pending |
| `healpy.dir2vec` | `(theta, phi=None, lonlat=False)` | 11 / test_rotator | pending |
| `healpy.disable_warnings` | `()` | 13 / namespace review | pending |
| `healpy.dist2holes` | `(m, maxdist=3.141592653589793)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.enable_warnings` | `()` | 13 / namespace review | pending |
| `healpy.fit_dipole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.fit_monopole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.fitsfunc` | `module` | 13 / namespace review | pending |
| `healpy.fitsfunc.getformat` | `(t)` | 12 / test_fitsfunc | pending |
| `healpy.fitsfunc.read_alm` | `(filename, hdu=1, return_mmax=False)` | 12 / test_fitsfunc | pending |
| `healpy.fitsfunc.read_cl` | `(filename)` | 12 / test_fitsfunc | pending |
| `healpy.fitsfunc.read_map` | `(filename, field=0, dtype=None, nest=False, partial=False, hdu=1, h=False, verbose=True, memmap=False)` | 12 / test_fitsfunc | pending |
| `healpy.fitsfunc.write_alm` | `(filename, alms, out_dtype=None, lmax=-1, mmax=-1, mmax_in=-1, overwrite=False)` | 12 / test_fitsfunc | pending |
| `healpy.fitsfunc.write_cl` | `(filename, cl, dtype=None, overwrite=False)` | 12 / test_fitsfunc | pending |
| `healpy.fitsfunc.write_map` | `(filename, m, nest=False, dtype=None, fits_IDL=True, coord=None, partial=False, column_names=None, column_units=None, extra_header=(), overwrite=False)` | 12 / test_fitsfunc | pending |
| `healpy.gauss_beam` | `(fwhm, lmax=512, pol=False)` | 10 / test_sphtfunc | pending |
| `healpy.get_all_neighbours` | `(nside, theta, phi=None, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.get_interp_val` | `(m, theta, phi, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.get_interp_weights` | `(nside, theta, phi=None, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.get_map_size` | `(m)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.get_nside` | `(m)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.gnomview` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=200, ysize=None, reso=1.5, title='Gnomonic view', nest=False, remove_dip=False, remove_mono=False, gal_cut=0, min=None, max=None, flip='astro', format='%.3g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', norm=None, hold=False, sub=None, reuse_axes=False, margins=None, notext=False, return_projected_map=False, no_plot=False, alpha=None)` | display | excluded |
| `healpy.graticule` | `(dpar=None, dmer=None, coord=None, local=None, **kwds)` | display | excluded |
| `healpy.hotspots` | `(m)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.isnpixok` | `(npix)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.isnsideok` | `(nside, nest=False)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.line_integral_convolution` | `(Q, U, steps=100, kernel_steps=50, step_radian=0.003, pol_min=-1e+30, pol_max=1e+30, rand_seed=42, ell=None, texture=None, modulate=False)` | 09 / test_line_integral_convolution | pending |
| `healpy.ma` | `(m, badval=-1.6375e+30, rtol=1e-05, atol=1e-08, copy=True)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.map2alm` | `(maps, lmax=None, mmax=None, iter=3, pol=True, use_weights=False, datapath=None, gal_cut=0, use_pixel_weights=False, verbose=True)` | 04 / test_sphtfunc | partial |
| `healpy.map2alm_lsq` | `(maps, lmax, mmax, pol=True, tol=1e-10, maxiter=20)` | 07 / test_sphtfunc | pending |
| `healpy.map2alm_spin` | `(maps, spin, lmax=None, mmax=None)` | 06 / test_spinfunc | pending |
| `healpy.maptype` | `(m)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.mask_bad` | `(m, badval=-1.6375e+30, rtol=1e-05, atol=1e-08)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.mask_good` | `(m, badval=-1.6375e+30, rtol=1e-05, atol=1e-08)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.matplotlib` | `module` | 13 / namespace review | pending |
| `healpy.max_pixrad` | `(nside, degrees=False)` | 08 / test_pixelfunc | partial |
| `healpy.mollview` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=800, title='Mollweide view', nest=False, min=None, max=None, flip='astro', remove_dip=False, remove_mono=False, gal_cut=0, format='%g', format2='%g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', notext=False, norm=None, hold=False, reuse_axes=False, margins=None, sub=None, nlocs=2, return_projected_map=False, alpha=None)` | display | excluded |
| `healpy.mollzoom` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=800, title='Mollweide view', nest=False, min=None, max=None, flip='astro', remove_dip=False, remove_mono=False, gal_cut=0, format='%g', cmap=None, norm=None, hold=False, margins=None, sub=None)` | display | excluded |
| `healpy.nest2ring` | `(nside, ipix)` | 08 / test_pixelfunc | partial |
| `healpy.newprojplot` | `(theta, phi, fmt=None, lonlat=False, **kwargs)` | display | excluded |
| `healpy.newvisufunc` | `module` | display | excluded |
| `healpy.newvisufunc.newprojplot` | `(theta, phi, fmt=None, lonlat=False, **kwargs)` | display | excluded |
| `healpy.newvisufunc.projview` | `(m=None, fig=None, rot=None, coord=None, unit='', xsize=1000, width=None, nest=False, min=None, max=None, flip='astro', format='%g', cbar=True, cmap='viridis', badcolor='grey', bgcolor='white', norm=None, norm_dict=None, graticule=False, graticule_labels=False, rot_graticule=False, graticule_coord=None, override_rot_graticule_properties=None, return_only_data=False, projection_type='mollweide', cb_orientation='horizontal', xlabel=None, ylabel=None, longitude_grid_spacing=60, latitude_grid_spacing=30, override_plot_properties=None, title=None, rlabel=None, llabel=None, xtick_label_color='black', ytick_label_color='black', graticule_color=None, fontname=None, fontsize=None, phi_convention='counterclockwise', custom_xtick_labels=None, custom_ytick_labels=None, cbar_ticks=None, show_tickmarkers=False, extend=None, invRot=True, sub=111, reuse_axes=False, margins=None, hold=False, remove_dip=False, remove_mono=False, gal_cut=0, **kwargs)` | display | excluded |
| `healpy.npix2nside` | `(npix)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.npix2order` | `(npix)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.nside2npix` | `(nside)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.nside2order` | `(nside)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.nside2pixarea` | `(nside, degrees=False)` | 08 / test_pixelfunc | pending |
| `healpy.nside2resol` | `(nside, arcmin=False)` | 08 / test_pixelfunc | pending |
| `healpy.order2npix` | `(order)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.order2nside` | `(order)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.orthview` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=800, half_sky=False, title='Orthographic view', nest=False, min=None, max=None, flip='astro', remove_dip=False, remove_mono=False, gal_cut=0, format='%g', format2='%g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', notext=False, norm=None, hold=False, margins=None, sub=None, reuse_axes=False, return_projected_map=False, alpha=None)` | display | excluded |
| `healpy.pix2ang` | `(nside, ipix, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pix2ring` | `(nside, pix, nest=False)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pix2vec` | `(nside, ipix, nest=False)` | 08 / test_pixelfunc | partial |
| `healpy.pix2xyf` | `(nside, ipix, nest=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc` | `module` | 13 / namespace review | pending |
| `healpy.pixelfunc.UNSEEN` | `constant (float)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.ang2pix` | `(nside, theta, phi, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.ang2vec` | `(theta, phi, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.fit_dipole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.fit_monopole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.get_all_neighbours` | `(nside, theta, phi=None, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.get_interp_val` | `(m, theta, phi, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.get_interp_weights` | `(nside, theta, phi=None, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.get_map_size` | `(m)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.get_min_valid_nside` | `(npix)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pixelfunc.get_nside` | `(m)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.isnpixok` | `(npix)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pixelfunc.isnsideok` | `(nside, nest=False)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pixelfunc.ma` | `(m, badval=-1.6375e+30, rtol=1e-05, atol=1e-08, copy=True)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.maptype` | `(m)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.mask_bad` | `(m, badval=-1.6375e+30, rtol=1e-05, atol=1e-08)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.mask_good` | `(m, badval=-1.6375e+30, rtol=1e-05, atol=1e-08)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.max_pixrad` | `(nside, degrees=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.nest2ring` | `(nside, ipix)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.npix2nside` | `(npix)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pixelfunc.nside2npix` | `(nside)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pixelfunc.nside2order` | `(nside)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pixelfunc.nside2pixarea` | `(nside, degrees=False)` | 08 / test_pixelfunc | pending |
| `healpy.pixelfunc.nside2resol` | `(nside, arcmin=False)` | 08 / test_pixelfunc | pending |
| `healpy.pixelfunc.order2nside` | `(order)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.pixelfunc.pix2ang` | `(nside, ipix, nest=False, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.pix2vec` | `(nside, ipix, nest=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.remove_dipole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0, fitval=False, copy=True, verbose=True)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.remove_monopole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0, fitval=False, copy=True, verbose=True)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.reorder` | `(map_in, inp=None, out=None, r2n=None, n2r=None)` | 09 / test_pixelfunc, test_query | partial |
| `healpy.pixelfunc.ring2nest` | `(nside, ipix)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.ud_grade` | `(map_in, nside_out, pess=False, order_in='RING', order_out=None, power=None, dtype=None)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.pixelfunc.vec2ang` | `(vectors, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixelfunc.vec2pix` | `(nside, x, y, z, nest=False)` | 08 / test_pixelfunc | partial |
| `healpy.pixwin` | `(nside, pol=False, lmax=None)` | 10 / test_sphtfunc | pending |
| `healpy.projaxes` | `module` | display | excluded |
| `healpy.projector` | `module` | display | excluded |
| `healpy.projector.CartesianProj` | `(rot=None, coord=None, xsize=800, ysize=None, lonra=None, latra=None, **kwds)` | display | excluded |
| `healpy.projector.GnomonicProj` | `(rot=None, coord=None, xsize=None, ysize=None, reso=None, **kwds)` | display | excluded |
| `healpy.projector.MollweideProj` | `(rot=None, coord=None, xsize=800, **kwds)` | display | excluded |
| `healpy.projector.SphericalProj` | `(rot=None, coord=None, flipconv=None, **kwds)` | display | excluded |
| `healpy.projplot` | `(*args, **kwds)` | display | excluded |
| `healpy.projscatter` | `(*args, **kwds)` | display | excluded |
| `healpy.projtext` | `(*args, **kwds)` | display | excluded |
| `healpy.projview` | `(m=None, fig=None, rot=None, coord=None, unit='', xsize=1000, width=None, nest=False, min=None, max=None, flip='astro', format='%g', cbar=True, cmap='viridis', badcolor='grey', bgcolor='white', norm=None, norm_dict=None, graticule=False, graticule_labels=False, rot_graticule=False, graticule_coord=None, override_rot_graticule_properties=None, return_only_data=False, projection_type='mollweide', cb_orientation='horizontal', xlabel=None, ylabel=None, longitude_grid_spacing=60, latitude_grid_spacing=30, override_plot_properties=None, title=None, rlabel=None, llabel=None, xtick_label_color='black', ytick_label_color='black', graticule_color=None, fontname=None, fontsize=None, phi_convention='counterclockwise', custom_xtick_labels=None, custom_ytick_labels=None, cbar_ticks=None, show_tickmarkers=False, extend=None, invRot=True, sub=111, reuse_axes=False, margins=None, hold=False, remove_dip=False, remove_mono=False, gal_cut=0, **kwargs)` | display | excluded |
| `healpy.query_disc` | `(nside, vec, radius, inclusive=False, fact=4, nest=False, buff=None)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.query_polygon` | `(nside, vertices, inclusive=False, fact=4, nest=False, buff=None)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.query_strip` | `(nside, theta1, theta2, inclusive=False, nest=False, buff=None)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.read_alm` | `(filename, hdu=1, return_mmax=False)` | 12 / test_fitsfunc | pending |
| `healpy.read_cl` | `(filename)` | 12 / test_fitsfunc | pending |
| `healpy.read_map` | `(filename, field=0, dtype=None, nest=False, partial=False, hdu=1, h=False, verbose=True, memmap=False)` | 12 / test_fitsfunc | pending |
| `healpy.remove_dipole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0, fitval=False, copy=True, verbose=True)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.remove_monopole` | `(m, nest=False, bad=-1.6375e+30, gal_cut=0, fitval=False, copy=True, verbose=True)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.reorder` | `(map_in, inp=None, out=None, r2n=None, n2r=None)` | 09 / test_pixelfunc, test_query | partial |
| `healpy.resize_alm` | `(alm, lmax, mmax, lmax_out, mmax_out)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.ring2nest` | `(nside, ipix)` | 08 / test_pixelfunc | partial |
| `healpy.ringinfo` | `(nside, ring)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.rotate_alm` | `(alm, psi=0.0, theta=0.0, phi=0.0, matrix=None, lmax=None, mmax=None)` | 11 / test_rotator | pending |
| `healpy.rotator` | `module` | 13 / namespace review | pending |
| `healpy.rotator.Rotator` | `(rot=None, coord=None, inv=None, deg=True, eulertype='ZYX')` | 11 / test_rotator | pending |
| `healpy.rotator.angdist` | `(dir1, dir2, lonlat=False)` | 11 / test_rotator | pending |
| `healpy.rotator.dir2vec` | `(theta, phi=None, lonlat=False)` | 11 / test_rotator | pending |
| `healpy.rotator.rotateDirection` | `(rotmat, theta, phi=None, do_rot=True, lonlat=False)` | 11 / test_rotator | pending |
| `healpy.rotator.rotateVector` | `(rotmat, vec, vy=None, vz=None, do_rot=True)` | 11 / test_rotator | pending |
| `healpy.rotator.vec2dir` | `(vec, vy=None, vz=None, lonlat=False)` | 11 / test_rotator | pending |
| `healpy.set_g_clim` | `(vmin, vmax)` | display | excluded |
| `healpy.smoothalm` | `(alms, fwhm=0.0, sigma=None, beam_window=None, pol=True, mmax=None, verbose=True, inplace=True)` | 10 / test_sphtfunc | pending |
| `healpy.smoothing` | `(map_in, fwhm=0.0, sigma=None, beam_window=None, pol=True, iter=3, lmax=None, mmax=None, use_weights=False, use_pixel_weights=False, datapath=None, verbose=True, nest=False)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc` | `module` | 13 / namespace review | pending |
| `healpy.sphtfunc.Alm` | `()` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.sphtfunc.alm2cl` | `(alms1, alms2=None, lmax=None, mmax=None, lmax_out=None, nspec=None)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.alm2map` | `(alms, nside, lmax=None, mmax=None, pixwin=False, fwhm=0.0, sigma=None, pol=True, inplace=False, verbose=True)` | 04 / test_sphtfunc | partial |
| `healpy.sphtfunc.alm2map_der1` | `(alm, nside, lmax=None, mmax=None)` | 06 / test_spinfunc | pending |
| `healpy.sphtfunc.alm2map_spin` | `(alms, nside, spin, lmax, mmax=None)` | 06 / test_spinfunc | pending |
| `healpy.sphtfunc.almxfl` | `(alm, fl, mmax=None, inplace=False)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.anafast` | `(map1, map2=None, nspec=None, lmax=None, mmax=None, iter=3, alm=False, pol=True, use_weights=False, datapath=None, gal_cut=0, use_pixel_weights=False)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.beam2bl` | `(beam, theta, lmax)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.bl2beam` | `(bl, theta)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.gauss_beam` | `(fwhm, lmax=512, pol=False)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.map2alm` | `(maps, lmax=None, mmax=None, iter=3, pol=True, use_weights=False, datapath=None, gal_cut=0, use_pixel_weights=False, verbose=True)` | 04 / test_sphtfunc | partial |
| `healpy.sphtfunc.map2alm_lsq` | `(maps, lmax, mmax, pol=True, tol=1e-10, maxiter=20)` | 07 / test_sphtfunc | pending |
| `healpy.sphtfunc.map2alm_spin` | `(maps, spin, lmax=None, mmax=None)` | 06 / test_spinfunc | pending |
| `healpy.sphtfunc.pixwin` | `(nside, pol=False, lmax=None)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.resize_alm` | `(alm, lmax, mmax, lmax_out, mmax_out)` | 01 / test_pixelfunc, test_sphtfunc | partial |
| `healpy.sphtfunc.smoothalm` | `(alms, fwhm=0.0, sigma=None, beam_window=None, pol=True, mmax=None, verbose=True, inplace=True)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.smoothing` | `(map_in, fwhm=0.0, sigma=None, beam_window=None, pol=True, iter=3, lmax=None, mmax=None, use_weights=False, use_pixel_weights=False, datapath=None, verbose=True, nest=False)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.synalm` | `(cls, lmax=None, mmax=None, new=False, verbose=True)` | 10 / test_sphtfunc | pending |
| `healpy.sphtfunc.synfast` | `(cls, nside, lmax=None, mmax=None, alm=False, pol=True, pixwin=False, fwhm=0.0, sigma=None, new=False, verbose=True)` | 10 / test_sphtfunc | pending |
| `healpy.synalm` | `(cls, lmax=None, mmax=None, new=False, verbose=True)` | 10 / test_sphtfunc | pending |
| `healpy.synfast` | `(cls, nside, lmax=None, mmax=None, alm=False, pol=True, pixwin=False, fwhm=0.0, sigma=None, new=False, verbose=True)` | 10 / test_sphtfunc | pending |
| `healpy.ud_grade` | `(map_in, nside_out, pess=False, order_in='RING', order_out=None, power=None, dtype=None)` | 09 / test_pixelfunc, test_query | pending |
| `healpy.utils` | `module` | 13 / namespace review | pending |
| `healpy.vec2ang` | `(vectors, lonlat=False)` | 08 / test_pixelfunc | partial |
| `healpy.vec2dir` | `(vec, vy=None, vz=None, lonlat=False)` | 11 / test_rotator | pending |
| `healpy.vec2pix` | `(nside, x, y, z, nest=False)` | 08 / test_pixelfunc | partial |
| `healpy.version` | `module` | 13 / namespace review | pending |
| `healpy.visufunc` | `module` | display | excluded |
| `healpy.visufunc.cartview` | `(map=None, fig=None, rot=None, zat=None, coord=None, unit='', xsize=800, ysize=None, lonra=None, latra=None, title='Cartesian view', nest=False, remove_dip=False, remove_mono=False, gal_cut=0, min=None, max=None, flip='astro', format='%.3g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', norm=None, aspect=None, hold=False, sub=None, reuse_axes=False, margins=None, notext=False, return_projected_map=False, alpha=None)` | display | excluded |
| `healpy.visufunc.delgraticules` | `()` | display | excluded |
| `healpy.visufunc.gnomview` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=200, ysize=None, reso=1.5, title='Gnomonic view', nest=False, remove_dip=False, remove_mono=False, gal_cut=0, min=None, max=None, flip='astro', format='%.3g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', norm=None, hold=False, sub=None, reuse_axes=False, margins=None, notext=False, return_projected_map=False, no_plot=False, alpha=None)` | display | excluded |
| `healpy.visufunc.graticule` | `(dpar=None, dmer=None, coord=None, local=None, **kwds)` | display | excluded |
| `healpy.visufunc.mollview` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=800, title='Mollweide view', nest=False, min=None, max=None, flip='astro', remove_dip=False, remove_mono=False, gal_cut=0, format='%g', format2='%g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', notext=False, norm=None, hold=False, reuse_axes=False, margins=None, sub=None, nlocs=2, return_projected_map=False, alpha=None)` | display | excluded |
| `healpy.visufunc.orthview` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=800, half_sky=False, title='Orthographic view', nest=False, min=None, max=None, flip='astro', remove_dip=False, remove_mono=False, gal_cut=0, format='%g', format2='%g', cbar=True, cmap=None, badcolor='gray', bgcolor='white', notext=False, norm=None, hold=False, margins=None, sub=None, reuse_axes=False, return_projected_map=False, alpha=None)` | display | excluded |
| `healpy.visufunc.projplot` | `(*args, **kwds)` | display | excluded |
| `healpy.visufunc.projscatter` | `(*args, **kwds)` | display | excluded |
| `healpy.visufunc.projtext` | `(*args, **kwds)` | display | excluded |
| `healpy.write_alm` | `(filename, alms, out_dtype=None, lmax=-1, mmax=-1, mmax_in=-1, overwrite=False)` | 12 / test_fitsfunc | pending |
| `healpy.write_cl` | `(filename, cl, dtype=None, overwrite=False)` | 12 / test_fitsfunc | pending |
| `healpy.write_map` | `(filename, m, nest=False, dtype=None, fits_IDL=True, coord=None, partial=False, column_names=None, column_units=None, extra_header=(), overwrite=False)` | 12 / test_fitsfunc | pending |
| `healpy.xyf2pix` | `(nside, x, y, face, nest=False)` | 08 / test_pixelfunc | partial |
| `healpy.zoomtool` | `module` | display | excluded |
| `healpy.zoomtool.mollzoom` | `(map=None, fig=None, rot=None, coord=None, unit='', xsize=800, title='Mollweide view', nest=False, min=None, max=None, flip='astro', remove_dip=False, remove_mono=False, gal_cut=0, format='%g', cmap=None, norm=None, hold=False, margins=None, sub=None)` | display | excluded |
