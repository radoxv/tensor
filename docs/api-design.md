# API Design Standard

`radoxv/tensor` implements V6 Design Standard 0.2 consistently with
`radoxv/base`, `radoxv/memory`, and `radoxv/kernels`.

## Core Principles

1. **Native first:** use V's `?T`, `!T`, `IError`, `[]T`, and concrete structs.
   No custom `Result[T]` wrappers, global singletons, or speculative runtime
   interfaces.
2. **Mechanism separated from policy:** every behavioral choice is an explicit
   parameter whose zero value is `.unset` and fails closed:
   - `tensor`: `MemoryOrder`, `DType`, `DeviceType`
   - `memory`: `AliasPolicy`
   - `kernels`: `FpMode`, `NanPolicy`, `OverflowPolicy`
   - `tensor.quantized`: `QuantDType`, `QuantGranularity`, `QuantSymmetry`,
     `QuantRounding`, `CalibrationMethod`, `PackFormat`, `AccumPolicy`, plus
     explicit `min_scale > 0.0` floor and `block_size`.
3. **Visible costs:**
   - Zero-copy views: `as_view`, `as_mut_view`, `reshape_view`, `transpose`,
     `transpose_2d`, `swap_axes`, `slice_axis`, `flip_axis`, `broadcast_to`.
     `reshape_view` fails closed (`err_non_contiguous`) rather than silently
     allocating a copy.
   - Explicit allocations: `zeros`, `full`, `from_slice`, `clone`,
     `reshape_copy`, `dequantize_f64`, `unpack_f64`, `encode_bytes`.
   - Caller-provided output buffers: `copy_into`, `add_into_f64`,
     `scale_into_f64`, `axpy_into_f64`, `matmul_into_f64`,
     `dequantize_into_f64`, `unpack_into_f64`, `encode_into`,
     `gemv_packed_into_f64`.
4. **Zero-allocation convenience accessors:** alongside general rank-N slice
   APIs (`new_shape([]int)`, `at([]int)`), fixed-rank helpers (`shape_1d`..
   `shape_4d`, `at_1d`..`at_3d`, `set_1d`..`set_3d`, `transpose_2d`) avoid
   temporary slice literals under `-gc none`.
5. **Error atomicity:** every mutating `*_into`, `set`, `fill`, and
   `consume_into_tensor` call validates policies, shapes, bounds, aliasing,
   dtypes, and finiteness (under `NanPolicy.reject`) before mutating output or
   consuming ownership.

## Disjoint Stable Error Codes & Lower-Layer Translation

All errors are constructed with `base.errors.new_literal(code, category, msg)`
so control flow inspects `errors.code_of(err)` and `errors.category_of(err)`,
never fragile diagnostic prose. Error codes in `radoxv/tensor` occupy
`66000..66199` (disjoint from `radoxv/base` `2000..`, `radoxv/memory`
`10000..`, `radoxv/kernels` `20000..`, and sibling `radoxv/query` `60000..`).

**Lower-layer translation invariant:** when `tensor` or `tensor.quantized`
intercepts an error from `base.resources`, `memory`, or `kernels`, it maps the
cause into the module's own stable error code range and calls
`base.errors.destroy_error(err)` on the intercepted lower-layer `IError` before
returning the new `errors.new_literal(...)` (avoiding leaks under `-gc none`).
Note that `errors.new_literal` allocates a boxed `StructuredError`; zero-allocation
claims therefore apply to the success path only.

| Module | Code range | Constants |
| --- | --- | --- |
| `tensor` | `66000..66099` | `err_invalid_policy` (66001), `err_invalid_shape` (66002), `err_overflow` (66003), `err_incompatible_broadcast` (66004), `err_invalid_axis` (66005), `err_out_of_bounds` (66006), `err_non_contiguous` (66007), `err_uninitialized` (66008), `err_overlap_denied` (66009), `err_shape_mismatch` (66010), `err_dtype_mismatch` (66011), `err_unsupported_device` (66012), `err_nan_or_inf` (66013), `err_allocation_failed` (66014), `err_limit_exceeded` (66015), `err_already_consumed` (66016), `err_invalid_alignment` (66017), `err_unsupported_version` (66018) |
| `tensor.quantized` | `66100..66199` | `err_invalid_policy` (66101), `err_invalid_scale` (66102), `err_invalid_zero_point` (66103), `err_invalid_shape` (66104), `err_shape_mismatch` (66105), `err_nan_or_inf` (66106), `err_overflow` (66107), `err_uninitialized` (66108), `err_corrupt_format` (66109), `err_unsupported_format` (66110), `err_invalid_calibration` (66111), `err_out_of_bounds` (66112), `err_allocation_failed` (66113), `err_limit_exceeded` (66114), `err_overlap_denied` (66115) |

## API Review Checklist

- [ ] Every public verb matches Design Standard 0.2 (`new_*`, `as_*`, `*_into`,
      `*_view`, `*_copy`, `clone`, `destroy`).
- [ ] Zero-value structs and `.unset` policies fail closed.
- [ ] Mutating operations preserve error atomicity on every rejection path.
- [ ] Ownership, lifetime invalidation, and `-gc none` teardown are documented.
- [ ] Negative cases, independent reference oracles, and DRIFT contracts cover
      all promised invariants.
