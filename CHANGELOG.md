# Changelog

All notable changes to `radoxv/tensor` are documented in this file.

## [Unreleased]

- Implement root module `tensor` (`DType`, `Device`, `Shape`, `TensorLayout`,
  `TensorView[T]`, `TensorMutView[T]`, `Tensor[T]`, DLPack v1.0
  `DLManagedTensorVersioned` C-ABI interop with Boehm GC rooting and `-gc none`
  idempotent teardown, and strided `f64`/`i64` ops delegating to `radoxv/kernels`).
- Implement submodule `tensor.quantized` (`Scale`, `QuantParams`,
  `QuantizedTensor`, measured-error `Calibration`, CRC32C-checked versioned
  `PackedWeights` in `q8_0_v1`/`q4_0_v1` formats, and overflow-controlled
  `QuantizedDot` and packed GEMV).
- Add native unit, negative, boundary, and fixed-seed law test suites, runnable
  examples, and 5 owner-approved DRIFT contracts (52 verified cases).

## 0.1.0

- Initial release of `radoxv/tensor` (Phase 06 of the `radoxv` V6 ecosystem),
  built on `radoxv/base`, `radoxv/memory`, and `radoxv/kernels` with full
  default-GC and `-gc none` ASan/LSan/UBSan verification.
