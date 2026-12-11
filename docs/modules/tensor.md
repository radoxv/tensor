# Module `tensor` Specification

Import: `import tensor`

Root module of `radoxv/tensor` (V6 `tensor` P1 surface). Provides typed element
and device descriptors, stack-allocated `Shape` and checked signed-stride
`TensorLayout`, non-owning `TensorView[T]` / `TensorMutView[T]`, single-owner
`Tensor[T]` backed by `memory.Buffer[T]`, DLPack v1.0 C-ABI interoperability,
and strided/contiguous numeric operations delegating to `radoxv/kernels`.

## Error Codes (`66000..66099`)

All errors use `base.errors.new_literal(code, category, msg)` (disjoint from
`base`, `memory`, `kernels`, and sibling `query`). Lower-layer errors from
`memory`, `base.resources`, or `kernels` are translated into this range and
the intercepted lower-layer error is released via `errors.destroy_error(err)`:

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `66001` | `invalid_input` | `.unset` enum (`MemoryOrder`, `DType`, `DeviceType`, `FpMode`, `NanPolicy`, `OverflowPolicy`, `AliasPolicy`) |
| `err_invalid_shape` | `66002` | `invalid_input` | Negative dimension, rank > `max_rank`, invalid squeeze/unsqueeze |
| `err_overflow` | `66003` | `invalid_input` | Shape product, stride, offset, byte-size, or checked `i64` arithmetic overflow |
| `err_incompatible_broadcast` | `66004` | `invalid_input` | Shapes cannot broadcast under NumPy rules |
| `err_invalid_axis` | `66005` | `invalid_input` | Axis out of `[0, rank)`, duplicate/incomplete transpose permutation, or wrong rank for `transpose_2d` |
| `err_out_of_bounds` | `66006` | `invalid_input` | Element index, slice range, non-positive slice step, or strided view extent outside `[0, buf_len)` |
| `err_non_contiguous` | `66007` | `invalid_input` | `reshape_view` impossible without copying, or contiguous layout required for `as_memory_view` |
| `err_uninitialized` | `66008` | `invalid_input` | Zero-value or destroyed `Shape`, `TensorLayout`, `Tensor`, `TensorView`, `TensorMutView`, or `DLPackCapsule` |
| `err_overlap_denied` | `66009` | `conflict` | Self-overlapping mutable view layout or disallowed source/destination span overlap |
| `err_shape_mismatch` | `66010` | `invalid_input` | Mismatched element count, rank, or shape between operands or destination |
| `err_dtype_mismatch` | `66011` | `invalid_input` | Unsupported V type `T` or DLPack `DType` mismatch (`lanes != 1`, unknown code/bits) |
| `err_unsupported_device` | `66012` | `unsupported` | Invalid device ID in `new_device`, or non-CPU device on CPU DLPack import/compute |
| `err_nan_or_inf` | `66013` | `invalid_input` | Non-finite input or result under `kernels.NanPolicy.reject` |
| `err_allocation_failed` | `66014` | `unavailable` | Backing `memory.Buffer` or DLPack metadata allocation failed |
| `err_limit_exceeded` | `66015` | `limit_exceeded` | `base.resources.Budget` exhausted or backing byte span exceeds `max_int` |
| `err_already_consumed` | `66016` | `closed` | `DLPackCapsule` was already consumed via `take_managed_ptr()` |
| `err_invalid_alignment` | `66017` | `invalid_input` | Non-power-of-two, sub-natural, or unaligned `byte_offset`/pointer alignment |
| `err_unsupported_version` | `66018` | `unsupported` | Unsupported DLPack `DLPackVersion.major` (must be `1`) |

## Core Types and Policies

- `pub const version = '0.1.0'`
- `pub const max_rank = 16`
- `pub enum DType { unset, f64, f32, i64, i32, i16, i8, u64, u32, u16, u8, boolean }`
  - `dtype_of[T]() !DType`, `(d DType) byte_size() !u64`, `is_valid()`, `is_float()`, `is_signed_int()`, `is_unsigned_int()`, `is_integer()`
- `pub enum DeviceType { unset, cpu, cuda, cuda_host, opencl, vulkan, metal, rocm, webgpu }`
- `pub struct Device { pub: kind DeviceType, id i32 }`
  - `cpu_device() Device`, `new_device(kind DeviceType, id i32) !Device`, `(d Device) is_valid() bool`, `is_cpu() bool`, `equals(other Device) bool`
- `pub enum MemoryOrder { unset, row_major, col_major }`

## `Shape` (Stack Value, 0 Allocations)

- Constructors: `new_shape(dims []int) !Shape`, `new_shape_i64(dims []i64) !Shape`,
  `scalar_shape() Shape`, `shape_1d(d0 i64) !Shape`, `shape_2d(d0 i64, d1 i64) !Shape`,
  `shape_3d(d0 i64, d1 i64, d2 i64) !Shape`, `shape_4d(d0 i64, d1 i64, d2 i64, d3 i64) !Shape`.
- Queries: `is_valid()`, `rank()`, `numel()`, `is_scalar()`, `is_empty()`, `dim(axis int) !i64`,
  `copy_dims_into(mut dst []i64) !int`, `equals(other Shape) bool`.
- Transforms: `broadcast(other Shape) !Shape`, `squeeze(axis int) !Shape`, `unsqueeze(axis int) !Shape`.
- Invariants:
  - All dimensions are checked for `< 0` first (`err_invalid_shape`), independent of axis order.
  - Rank `0` (`scalar_shape()`) has `numel() == 1`.
  - Any axis with `dim == 0` produces `numel() == 0` (valid empty shape).
  - For non-empty shapes, the checked dimension product must fit in `i64` (`<= max_i64`), failing with `err_overflow` otherwise.
  - Zero-value `Shape{}` has `is_valid() == false`, `is_empty() == true` (consistent with `TensorLayout`/`Tensor`/views), and fails closed with `err_uninitialized`.

## `TensorLayout` (Stack Value, 0 Allocations)

- Constructors:
  - `contiguous_layout(shape Shape, order MemoryOrder) !TensorLayout` (for empty shapes, canonical strides use checked running product resetting to `1` after zero dims and rejecting suffix `i64` overflow with `err_overflow`)
  - `from_shape_strides(shape Shape, strides []i64, offset i64, buf_len i64) !TensorLayout`
- Queries: `is_valid()`, `shape()`, `rank()`, `numel()`, `is_empty()`, `offset()`, `buffer_len()`,
  `stride(axis int) !i64`, `min_offset() !i64`, `max_offset() !i64`, `offset_of(indices []int) !i64`,
  `offset_of_1d(i0 i64) !i64`, `offset_of_2d(i0 i64, i1 i64) !i64`, `offset_of_3d(i0 i64, i1 i64, i2 i64) !i64`,
  `is_c_contiguous()`, `is_f_contiguous()`, `is_contiguous()`, `has_internal_overlap()`, `equals(other TensorLayout) bool`.
- Zero-copy layout transforms:
  - `transpose(axes []int) !TensorLayout`, `transpose_2d() !TensorLayout`, `swap_axes(a int, b int) !TensorLayout`
  - `slice_axis(axis int, start i64, end i64, step i64) !TensorLayout` (`step >= 1`, half-open `[start, end)`, overflow-safe length `1 + (end - start - 1) / step`)
  - `flip_axis(axis int) !TensorLayout` (negative stride along `axis`; length-0 and length-1 axes are no-ops without negating `min_i64` stride)
  - `broadcast_to(target Shape) !TensorLayout` (zero stride on expanded axes)
  - `reshape_view(target Shape) !TensorLayout` (coalescing stride algorithm ignoring length-1 axes; fails closed with `err_non_contiguous` if impossible without copy)
- Invariants:
  - For every non-empty valid layout, exact checked `min_offset >= 0` and `max_offset < buf_len` across all signed strides (ignoring irrelevant strides on `dim == 1` axes).
  - For empty layouts (`numel == 0`), `0 <= offset <= buf_len`, and both `min_offset()` and `max_offset()` return `offset()`.
  - `has_internal_overlap()` is a sound conservative injectivity predicate: returns `false` for all hierarchical non-overlapping strided layouts (and all empty/singleton layouts), `true` for zero-stride broadcast axes and overlapping lattices, and conservatively `true` for non-hierarchical lattices (e.g., `dims=[3,2], strides=[2,3]`).

## `Tensor[T]`, `TensorView[T]`, and `TensorMutView[T]`

- Owning `Tensor[T]` (single owner; idempotent `destroy()` under `-gc none`; backed by `memory.Buffer[T]`):
  - `zeros[T](shape Shape, order MemoryOrder) !Tensor[T]`
  - `zeros_with_budget[T](shape Shape, order MemoryOrder, mut budget resources.Budget) !Tensor[T]`
  - `aligned_zeros[T](shape Shape, order MemoryOrder, align u64) !Tensor[T]`
  - `aligned_zeros_with_budget[T](shape Shape, order MemoryOrder, align u64, mut budget resources.Budget) !Tensor[T]`
  - `full[T](shape Shape, value T, order MemoryOrder) !Tensor[T]`
  - `from_slice[T](data []T, shape Shape, order MemoryOrder) !Tensor[T]`
  - Methods: `destroy()`, `is_valid()`, `shape()`, `layout()`, `dtype()`, `device()`, `rank()`, `numel()`, `is_empty()`, `is_c_contiguous()`, `is_f_contiguous()`, `alignment()`, `size_bytes()`, `at`, `at_1d`, `at_2d`, `at_3d`, `set`, `set_1d`, `set_2d`, `set_3d`, `fill`, `as_view()`, `as_mut_view()`, `as_memory_view()`, `as_memory_mut_view()`, `reshape_view`, `reshape_copy`, `transpose`, `transpose_2d`, `clone`, `copy_into`.
- Non-owning `TensorView[T]` and `TensorMutView[T]` (0 heap allocations on success; no `destroy()`):
  - Free constructors & overlap predicate: `view_from_memory[T]` (verifies `layout.buffer_len() <= i64(v.len())`), `mut_view_from_memory[T]` (verifies bounds and `!layout.has_internal_overlap()`), `reshape_view_memory[T]`, `reshape_view_slice[T]`, `mut_view_from_slice[T]`, `views_overlap[T](a, b) bool`.
  - Read-only `TensorView[T]` supports `reshape_view`, `reshape_copy`, `transpose`, `transpose_2d`, `swap_axes`, `slice_axis`, `flip_axis`, `broadcast_to`, `as_memory_view`, `clone`, `copy_into`, element accessors (`at`, `at_1d`, `at_2d`, `at_3d`).
  - Mutable `TensorMutView[T]` rejects internally overlapping layouts (`err_overlap_denied`) and supports `as_view`, element accessors (`at`, `at_1d`, `at_2d`, `at_3d`, `set`, `set_1d`, `set_2d`, `set_3d`, `fill`), `reshape_view_mut`, `transpose_mut`, `transpose_2d_mut`, `swap_axes_mut`, `slice_axis_mut`, `flip_axis_mut`, `as_memory_mut_view`, `copy_from`.

## DLPack v1.0 C-ABI Interoperability (`dlpack.v`)

Verified on 64-bit little-endian targets (Linux x86-64 / Windows x64; 32-bit C-ABI unsupported in `v0.1.0`):
- C-ABI structs using fixed-width integer types only (`i32`, `i64`, `u8`, `u16`, `u32`, `u64`, `voidptr`):
  `DLPackVersion` (8 B), `DLDevice` (8 B), `DLDataType` (4 B), `DLTensor` (48 B),
  `DLPackVersionedDeleter = fn (&DLManagedTensorVersioned)`, and
  `DLManagedTensorVersioned` (80 B; offsets `version=0`, `manager_ctx=8`, `deleter=16`, `flags=24`, `dl_tensor=32`).
- Single-owner `DLPackCapsule` with GC-safe rooting under Boehm GC, explicit release, and single-consumption:
  - `export_dlpack_borrowed[T](view TensorView[T]) !DLPackCapsule` (sets `flags = dlpack_flag_bitmask_read_only`)
  - `into_dlpack[T](mut t Tensor[T]) !DLPackCapsule` (O(1) move of `memory.Buffer[T]` + budget lease; zeroes `t` only at commit)
  - `(c &DLPackCapsule) is_valid() bool`, `is_consumed() bool`, `owns_data() bool`, `flags() u64`, `dtype() !DType`, `device() !Device`, `shape() !Shape`, `as_view[T]() !TensorView[T]`
  - `(mut c DLPackCapsule) take_managed_ptr() !&DLManagedTensorVersioned` (single consumption; second call returns `err_already_consumed`)
  - `(mut c DLPackCapsule) destroy()` (idempotent; no-op after `take_managed_ptr()` while preserving `is_consumed() == true`)
  - `@[unsafe] unsafe_view_from_dlpack[T](managed &DLManagedTensorVersioned, storage_elems i64) !TensorView[T]` (`storage_elems` measured from `dl_tensor.data` byte 0; supports `strides == nil` compact C-order; null `data` permitted only when `numel == 0 && byte_offset == 0`; for `T == bool`, caller guarantees foreign bytes hold canonical `0`/`1`)
  - `@[unsafe] unsafe_adopt_dlpack(managed &DLManagedTensorVersioned, storage_elems i64) !DLPackCapsule` (ownership-adoption boundary validating version, recognized device/dtype, rank, shape, and non-negative `storage_elems` so opaque/non-CPU descriptors can be safely owned and released; full CPU data/alignment/stride bounds are validated on `as_view`/`from_dlpack_copy`)
  - `from_dlpack_copy[T](cap &DLPackCapsule, order MemoryOrder) !Tensor[T]`
  - `consume_dlpack_copy[T](mut cap DLPackCapsule, order MemoryOrder) !Tensor[T]` (copies into owned `Tensor[T]` and releases `cap` atomically; `cap` stays intact on error)

## Compute Operations (`ops.v`)

All compute functions require CPU device, explicit policies, and preserve error atomicity:
- `sum_f64(v TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) !f64`
- `sum_compensated_f64(v TensorView[f64], nan_policy kernels.NanPolicy) !f64`
- `sum_i64(v TensorView[i64], overflow kernels.OverflowPolicy) !i64`
- `dot_f64(a TensorView[f64], b TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) !f64`
- `dot_compensated_f64(a TensorView[f64], b TensorView[f64], nan_policy kernels.NanPolicy) !f64`
- `add_into_f64(mut out TensorMutView[f64], a TensorView[f64], b TensorView[f64], alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !` (with NumPy broadcasting)
- `scale_into_f64(mut out TensorMutView[f64], a TensorView[f64], factor f64, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !`
- `axpy_into_f64(mut y TensorMutView[f64], alpha f64, x TensorView[f64], mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) !`
- `matmul_into_f64(mut out TensorMutView[f64], a TensorView[f64], b TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) !`
