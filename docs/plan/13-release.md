# 13 · Qualify the replacement

**Needs 00–12.** Do not infer full compatibility from successful transform tests.

1. Diff the public inventory against 00. Resolve remaining documented functions, aliases, deprecations and import paths. Classify each as verified, partial, missing or display-only exclusion. Link a test and benchmark or a reason timing is inapplicable. Record differences in return types, mutation, randomness, x64 requirements, JIT static arguments and data access.
2. Run a common client suite twice, changing only the import. Cover FITS → reorder → masked T/Q/U analysis → cross-spectra, simulation → beam → rotation → FITS, and pixel queries → interpolation → resolution change. Compare intermediate and final results. Run upstream-style regression cases including cookbook and deprecation tests. Track every skip.
3. Install built distributions into clean test environments with and without reference dependencies. Run offline smoke tests. Verify dependency isolation, package data, licenses, public documentation, examples and absence of visualization imports. Run CPU CI on changes and GPU qualification on a recorded hardware configuration.
4. Publish the complete validation.md matrix, raw samples, memory and compilation profiles, accuracy by size and component, and a migration guide. Include minimum supported versions and known limits.

**Exit** — Require passing numerical and performance gates for each advertised workload and a clean install. If any non-plotting contract remains partial or untested, publish a scoped compatibility statement listing exceptions. If GPU evidence is missing, leave GPU qualification pending. Return a prioritized issue for each gap with the smallest reproducer, expected result, measured result and owning task.
