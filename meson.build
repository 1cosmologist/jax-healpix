project('jax-healpix', version: '0.0.0', meson_version: '>=1.2.3')

python = import('python').find_installation(pure: true)
python.install_sources(
  'src/jax_healpix/__init__.py',
  'src/jax_healpix/_longitude.py',
  'src/jax_healpix/_bluestein.py',
  'src/jax_healpix/_latitude.py',
  'src/jax_healpix/pixelfunc.py',
  'src/jax_healpix/sphtfunc.py',
  subdir: 'jax_healpix',
)
