# Changelog

All notable changes to `radoxv/tensor` are documented in this file.

## [Unreleased]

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
