# Changelog

## v0.1.0 (2026-02-26)

### Feat

- add training sample for slangtoys
- add gpu implementation of MSE
- add parallel reduction shader and host modules
- add shader evaluation script

### Fix

- use correct uniform types to match shadertoy
- update samples to work with latest texture and training buffer bindings
- parallel reduction does not require channel count up front
- tests and samples use float64 to compute numpy sum on CPU
- support for single channel textures in parallel reduction
- disable mipmap
