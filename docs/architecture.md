# Architecture and Import DAG

`radoxv/tensor` occupies Phase 06 of the `radoxv` V6 library ecosystem. It is
the canonical semantic owner of multi-dimensional `Shape`, signed-stride
`TensorLayout`, typed `Tensor[T]`, non-owning `TensorView[T]` /
`TensorMutView[T]`, DLPack v1.0 C-ABI interoperability, and quantized inference
representations (`tensor.quantized`).

It deliberately **does not** redefine raw buffers, aligned memory management,
error taxonomy, resource budgets, or low-level SIMD/compensated scalar kernels.
Instead, it composes them directly from the verified lower layers.

## Module Graph (Strictly Acyclic)

```text
                tensor.quantized
                (Scale, QuantParams, Calibration,
                 QuantizedTensor, PackedWeights, QuantizedDot)
                       |
                       v
                    tensor
                (DType, Device, Shape, TensorLayout,
                 TensorView[T], TensorMutView[T], Tensor[T],
                 DLPackCapsule, strided f64/i64 ops)
                 /     |     \
                v      v      v
        kernels     memory     base
     (FpMode,       (Buffer,   (errors,
      NanPolicy,     Aligned,   resources)
      Overflow,      View,
      numeric,       MutView,
      arith, bits)   Alias)
```

Enforced by `python3 tools/check_imports.py` (`make check-imports`):

| Module | Allowed runtime imports | Forbidden in production |
| --- | --- | --- |
| `tensor` | `base.errors`, `base.resources`, `memory`, `kernels`, `kernels.arith`, `kernels.numeric`, `math`, `sync` | `tensor.quantized`, `drift_v`, `log`, `os`, higher/lateral ecosystem repos |
| `tensor.quantized` | `tensor`, `base.errors`, `base.resources`, `memory`, `kernels`, `kernels.bits`, `kernels.cpu`, `kernels.numeric`, `math`, `math.bits` | `drift_v`, `log`, `os`, higher/lateral ecosystem repos |

`tools/drift/tests/` is a separate dev-only test plane importing the vendored
`drift_v` bridge (`tools/drift/bridges/drift_v/`). No production module imports
DRIFT or testing frameworks.

## Internal File Organization

- Root module `tensor` (`module tensor`):
  - `tensor.v`: `version`, disjoint error codes (`66000..66099`), `DType`,
    `DeviceType`, `Device`, `MemoryOrder`, and owning `Tensor[T]`.
  - `shape.v`: stack-allocated `Shape` (`max_rank = 16`, explicit scalar
    fields `d0..d15` to avoid transitive fixed-array `memdup` under V 0.5.3
    `-gc none`), checked element count, NumPy broadcasting, `squeeze`, and
    `unsqueeze`.
  - `layout.v`: stack-allocated `TensorLayout` (explicit scalar stride fields
    `s0..s15`) with checked signed `i64` strides, exact min/max bounds
    verification, contiguity predicates, sound conservative internal-overlap
    rejection, `transpose`, `slice_axis`, `flip_axis`, `broadcast_to`, and
    coalescing `reshape_view`.
  - `view.v`: non-owning `TensorView[T]` and `TensorMutView[T]`, `memory.View`
    and `[]T` constructors, overlap-checked `copy_into`, explicit `clone` and
    `reshape_copy`.
  - `ops.v`: strided and contiguous tensor reductions, elementwise operations,
    broadcast addition, AXPY, and 2D matrix multiplication delegating strictly
    disjoint contiguous fast paths to `kernels`, `kernels.arith`, and
    `kernels.numeric`.
  - `dlpack.v`: DLPack v1.0 C-ABI structs (`DLPackVersion`, `DLDevice`,
    `DLDataType`, `DLTensor`, `DLManagedTensorVersioned`) and single-owner
    `DLPackCapsule` with GC-safe rooting under Boehm GC, borrowed read-only
    export, O(1) owning move, `unsafe_` foreign import/adoption, and
    single-consumption release.
- Submodule `tensor.quantized` (`quantized/`, `module quantized`):
  - `quantized/quantized.v`: disjoint error codes (`66100..66199`),
    `QuantDType`, `QuantGranularity`, `QuantSymmetry`, `QuantRounding`,
    `QuantScheme`, `Scale`, `QuantParams`, `QuantizedTensor`, and
    quantize/dequantize paths.
  - `quantized/calibration.v`: `CalibrationMethod`, `CalibrationConfig`,
    `CalibrationReport` (with measured `max_abs_error`, `mse`, `rmse`,
    `sqnr_db`, `clipped_count`), and per-tensor/per-channel calibration.
  - `quantized/pack.v`: versioned blockwise `PackedWeights` (`q8_0_v1`,
    `q4_0_v1`), little-endian wire encoding/decoding with `TXQW` magic and
    `kernels.bits.crc32c` integrity verification.
  - `quantized/dot.v`, `quantized/dot_i8_simd.h`: `AccumPolicy`
    (`.checked_i32`, `.checked_i64`, `.saturating_i32`), `QuantizedDotResult`,
    `PackedDotResult`, widening `i8` dot (`dot_i8_raw`, `dot_i8_view`, with
    runtime-dispatched AVX2 `vpmaddwd` via `kernels.cpu` and auto-vectorizable
    portable fallback), `dot_quantized`, `dot_packed_f64`,
    `dot_packed_quantized`, and `gemv_packed_into_f64`.

## Architectural Boundaries

1. **No buffer duplication:** `Tensor[T]`, `QuantParams`, `QuantizedTensor`,
   and `PackedWeights` own `memory.Buffer[T]` directly (with aligned allocations
   transferred into `memory.Buffer[T]` in O(1) via `memory.AlignedBuffer.into_buffer()`).
2. **Zero-allocation metadata views:** `Shape` and `TensorLayout` store up to
   `max_rank = 16` axes inline on the stack. As a result, `TensorView[T]` and
   `TensorMutView[T]` never allocate on view transformations (`transpose`,
   `slice_axis`, `flip_axis`, `broadcast_to`, `reshape_view`) and require no
   `destroy()`.
3. **CPU-only compute in `v0.2.0`:** Non-CPU device descriptors are preserved
   for DLPack metadata interoperability only; CPU compute and allocation fail
   closed on non-CPU devices.
