# Changelog

All notable changes to `radoxv/tensor` are documented in this file.

## [Unreleased]

## 0.2.0

- `tensor.quantized` (`quantized/dot.v`, `quantized/dot_i8_simd.h`): Accelerate widening signed `i8` dot products (`dot_i8_raw`, symmetric-`i8` `dot_quantized`, and `.q8_0_v1` symmetric-`i8` `dot_packed_quantized`) and add `dot_i8_view(a, b, accum)` for contiguous and strided rank-1 `TensorView[i8]` operands. Uses runtime host-verified AVX2 `vpmaddwd` widening accumulation (`kernels.cpu.host_dispatch_mask()`) with an auto-vectorizable portable `i32`-block-to-`i64` flush fallback (`<= 65536` elements per block, zero `i32` wrap even past `200,000` `(-128)*(-128)` pairs), mathematically certified prefix-safe `i32` chunks, and exact stepwise scalar fallback near `[min_i32, max_i32]` so prefix overflows followed by cancellation are never masked and `.saturating_i32` clamp counts remain bit-exact.
- `tensor.quantized` (`quantized/calibration.v`): Add opt-in single-pass histogram clipping calibration methods `CalibrationMethod.histogram_mse` (exact `(count, mean)` bin moments clamped to observed per-bin `[min, max]` over `num_bins in [16, 4096]`, power-of-two normalized compensated MSE evaluation preserving scale equivariance from `2^-600` to `1e150`, and Welford online mean fallback whenever `f64(samples.len) * absmax` overflows `f64`) and `CalibrationMethod.histogram_kl` (proportional-overlap KL-divergence entropy calibration over `num_bins in [256, 4096]`), adding explicit `CalibrationConfig.num_bins` and public bin-bound constants (`hist_mse_min_bins`, `hist_kl_min_bins`, `hist_max_bins`) while preserving `.mse_grid` and all existing methods unchanged.
- `tensor.quantized` (`quantized/calibration.v`): Eliminate a V 0.5.3 `-gc none` `memdup` leak in per-channel `calibrate_tensor_f64` by computing the aggregate `CalibrationReport` from the fitted `scales` slice prior to constructing the returned `QuantParams`.

## 0.1.1

- `tensor` (`ops.v`): Add simultaneous multi-operand contiguous axis collapse across `sum_f64`, `sum_compensated_f64`, `sum_i64`, `add_into_f64`, `scale_into_f64`, and `axpy_into_f64`. Adjacent non-singleton axes merge only when checked stride contiguity (`s_outer == dim_inner * s_inner`) holds simultaneously on every broadcasted operand (including the destination), handling rank-0 scalars, singleton axes, empty shapes, negative strides, and zero-stride broadcasts while preserving `views_overlap` pre-checks, `.strict` bit-exactness, and error atomicity.
- `tensor.quantized` (`quantized/dot.v`): Specialize `gemv_packed_into_f64` for `.q8_0_v1` and `.q4_0_v1` with in-register dequantization, block-aligned 4-row tiling, cross-row block-boundary and odd nibble-parity handling, blockwise overflow-free certificates with branchless Knuth TwoSum (and exact per-element Neumaier fallback on extreme magnitudes), and zero dense-matrix materialization while preserving `(q * scale) * x` ordering, per-row compensation, `NaN`/`Inf` policies, and error atomicity.
- CI & release: Update `v_deps` in `.github/workflows/ci.yml` to `base@v0.2.4`, `memory@v0.2.0`, and `kernels@v0.3.0`; add `bridge-provenance` as an explicit prerequisite of `drift-gate` in `Makefile`; and enable `attach_drift_evidence: true` in `.github/workflows/release.yml` (shared release workflow `v1.0.5`).

## 0.1.0

- Initial release of `radoxv/tensor` (Phase 06 of the `radoxv` V6 ecosystem),
  built on `radoxv/base`, `radoxv/memory`, and `radoxv/kernels` with full
  default-GC and `-gc none` ASan/LSan/UBSan verification.
- Root module `tensor` (`DType`, `Device`, `Shape`, `TensorLayout`,
  `TensorView[T]`, `TensorMutView[T]`, `Tensor[T]`, DLPack v1.0
  `DLManagedTensorVersioned` C-ABI interop, and strided `f64`/`i64` ops
  delegating to `radoxv/kernels`).
- Submodule `tensor.quantized` (`Scale`, `QuantParams`, `QuantizedTensor`,
  measured-error `Calibration`, CRC32C-checked versioned `PackedWeights` in
  `q8_0_v1`/`q4_0_v1` formats, and overflow-controlled `QuantizedDot` and
  packed GEMV), with 5 owner-approved DRIFT contracts (52 verified cases).
