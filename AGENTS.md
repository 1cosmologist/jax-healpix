# AGENTS.md 

# jax-healpix

### Project description
This project is meant to be a Python and JAX native implementation of Hierarchical Equal Area isoLatitude Pixelization (HEALPix) that reimplements libsharp and/or DUCC with JAX. The goal is to keep the same API, performance and accuracy while making the package GPU native. Note, the plotting utilities from healpy are not to be ported as a part of this project

### Development guidelines
- Avoid writing uneccessary code. Keep the code simple and human readable.
- Before creating any new code or making any code changes, make a plan and a describe it in a few sentences and get approval before implementing.
- Use the conda environment from /Users/shamik/opt/cmbenv/mac-0.0.1/conda
- Validate performance against the equivalent healpy functions. 
- Tests should be similar to healpy tests.
- Add documentation for every piece of code.