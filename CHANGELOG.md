# Changelog

All notable changes to `radoxv/tensor` are documented in this file.

## [Unreleased]

- Add a fail-closed Linux CI gate requiring 55% line coverage per executable library source file.
- **Tooling (`vlint.toml`):** enable `vlint 0.3.6` rules `mem-spawn-stack-addr-leak = "error"` (`vlang/v#35004`) and `mem-uninit-voidptr-hazard = "warn"` (76/76 rules).
- **CI & Concurrency (`tensor_test.v`, `Makefile`, `.github/workflows/ci.yml`, `docs/testing.md`, `README.md`):** add multi-threaded `spawn` ThreadSanitizer tests under `-gc none`, add `make tsan` and `make check-ci`, and enable `run_tsan: true` in CI.
- Bump `tools/drift/cli-version` to `0.16.2` and enable `vlint 0.3.5` (74 rules: `build-prod-lto-perf`, `mem-unsafe-mut-alias-hazard`).

## 0.2.1
- `tensor` (`view.v`, `dlpack.v`): Guard physical span and effective-address `u64` arithmetic in `views_overlap`, `check_tensor_overlap`, `as_memory_view`, `as_memory_mut_view`, `export_dlpack_borrowed`, and `unsafe_view_from_dlpack` with `memory.checked_mul_u64`/`checked_add_u64` so extreme offsets, `storage_elems`, or exclusive end addresses fail closed (`true` in `views_overlap`, `err_overflow` elsewhere) without wrapping modulo `2^64`, while preserving nil-data precedence on DLPack imports.
- `tensor` (`layout.v`, `dlpack.v`): Skip the unused outermost running-product multiplication in `contiguous_layout`, `reshape_view`, and null-stride `unsafe_view_from_dlpack` (preventing spurious `err_overflow` on empty shapes with a huge outer dimension while still rejecting genuine inner-suffix stride overflow); validate all axis bounds in `TensorLayout.offset_of` before strided offset arithmetic; and avoid spurious `err_overflow` in `TensorLayout.slice_axis` and `TensorLayout.flip_axis` on length-1 or empty-layout unreachable strides.
- `tensor` (`ops.v`): Validate non-empty original `a`/`b` operands under `kernels.NanPolicy.reject` before returning early on empty outputs in `add_into_f64` and `matmul_into_f64`, matching `scale_into_f64`, `axpy_into_f64`, and `gemv_packed_into_f64`.
- `tensor.quantized` (`quantized/quantized.v`, `quantized/dot.v`, `quantized/calibration.v`, `quantized/pack.v`): Fail closed with `err_nan_or_inf` in `Scale.dequantize_scalar` (and `QuantizedTensor.dequantize_at`) on `f64` overflow; enforce `check_scratch_cap` in `validate_scheme_params_shape` and replace infallible `[]T` large scratch allocations in `quantize_f64`, `quantize_f32`, `calibrate_tensor_f64`, `calibrate_f32`, `.percentile`, `pack_f64`, `pack_f32`, and `encode_bytes` with fallible `memory.buffer` storage (returning `err_allocation_failed` on OOM with streaming CRC32C in packing); validate all axis bounds before flat-index accumulation in `QuantizedTensor.flat_index_of`; use symmetric compensated `frexp`/`fma`/`ldexp` scaling in `dot_quantized` to guarantee commutativity and avoid spurious double-rounding overflow at `max_f64`; and independently power-of-two normalize residuals and signal (with canonical `(mantissa, exp)` MSE comparison and `ldexp`-first / log-difference fallback SQNR) in `.mse_grid`, `.histogram_mse`, and `CalibrationReport` so tiny-scale (`2^-600`) and mixed-magnitude (`[127 * 2^490, 2^-100]`) inputs preserve exact MSE/RMSE/SQNR while keeping ordinary-range `sqnr_db` bit-exact.
- Build (`Makefile`): Enable `-fno-wrapv` and `allocator_may_return_null=1` in `make lsan` so GCC UBSan actively enforces signed-integer-overflow freedom while allowing fallible OOM paths to be tested under ASan/LSan.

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
