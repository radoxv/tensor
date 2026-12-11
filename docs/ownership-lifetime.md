# Ownership, Lifetime, and `-gc none` Safety

`radoxv/tensor` supports both V's default GC and `-gc none` manual memory
management. V does not enforce compile-time borrow lifetimes; therefore every
public type declares explicit ownership, invalidation, and teardown rules.

## Ownership Classification

| Type | Ownership | Backing storage | Teardown under `-gc none` |
| --- | --- | --- | --- |
| `Shape`, `TensorLayout`, `Device`, `DType`, `Scale`, `QuantScheme`, `CalibrationConfig`, `CalibrationReport`, `QuantizedDotResult`, `PackedDotResult` | Pure value (stack only) | Explicit scalar fields (`d0..d15`, `s0..s15`, scalars) | None required; freely copyable |
| `TensorView[T]`, `TensorMutView[T]` | Non-owning view | Borrowed pointer + inline `TensorLayout` | None (`no destroy()`); invalidated immediately when owner is destroyed, moved, or resized |
| `Tensor[T]` | Single owner | `memory.Buffer[T]` (optional when `numel == 0`, optional `base.resources.Lease`) | Call `mut t.destroy()` once (idempotent); never shallow-copy owning structs |
| `DLPackCapsule` | Single owner | Uncollectable `DLManagedTensorVersioned`, `shape`/`strides` arrays, and typed owner context (`Buffer[T]`, GC-scanned under `$if gcboehm ?`) | Call `mut cap.destroy()` (idempotent) **or** transfer once via `take_managed_ptr()` / `consume_dlpack_copy()` |
| `QuantParams` | Single owner | `memory.Buffer[Scale]` | Call `mut p.destroy()` (idempotent) |
| `QuantizedTensor` | Single owner | `memory.Buffer[u8]` (optional when `numel == 0`) + deep-copied owned `QuantParams` | Call `mut q.destroy()` (idempotent) |
| `PackedWeights` | Single owner | `memory.Buffer[u8]` (optional when `numel == 0`) | Call `mut pw.destroy()` (idempotent) |

## Non-Owning Views & Invalidation Rules

1. **Lifetime bound:** a `TensorView[T]` or `TensorMutView[T]` borrows memory
   from an owning `Tensor[T]`, `memory.View[T]`/`memory.MutView[T]`, `[]T`, or
   live `DLPackCapsule`. It becomes dangling immediately if the backing owner
   is destroyed (`destroy()`), moved (`into_dlpack()`), or reallocated.
2. **Exclusive mutability & overlap:**
   - `TensorMutView[T]` rejects any layout where `has_internal_overlap()` is
     `true` (zero-stride broadcast axes, overlapping strided lattices, and
     conservatively non-hierarchical lattices) with `err_overlap_denied`.
   - Mutating operations (`copy_into`, `add_into_f64`, `scale_into_f64`,
     `axpy_into_f64`) require explicit `memory.AliasPolicy`. Physical byte
     spans `[base + min_off * sizeof(T), base + (max_off + 1) * sizeof(T))`
     are compared for every input against `out` (after broadcasting). Under
     `.forbid_overlap`, any overlap fails closed without mutating `dst`. Under
     `.allow_overlap`, overlap is permitted **only** when source and
     destination map every logical index to the exact same physical address
     (identical effective start address, identical active `(dim, stride)` per
     non-singleton axis, and no internal overlap); shifted subviews, transposed
     or flipped self-overlaps, and broadcast-into-source overlaps fail closed
     with `err_overlap_denied` without allocating hidden scratch.
   - `matmul_into_f64` and `gemv_packed_into_f64` require `out` to be strictly
     disjoint from inputs.
   - Note on budget escape: `zeros_with_budget` and `aligned_zeros_with_budget`
     charge backing storage to `base.resources.Budget`; copying helpers
     (`clone`, `reshape_copy`, `full`, `from_slice`, `from_dlpack_copy`) always
     allocate unbudgeted storage directly unless the caller constructs a
     budgeted destination tensor and copies into it via `copy_into`.

## DLPack v1.0 Single-Consumption & GC-Rooting Protocol

`DLPackCapsule` implements the DLPack v1.0 (`DLManagedTensorVersioned`)
ownership contract for both default Boehm GC and `-gc none`:

- **Borrowed export (`export_dlpack_borrowed`):** sets
  `flags = dlpack_flag_bitmask_read_only` and allocates the versioned
  descriptor, `shape`/`strides` arrays, and context via nullable
  `C.GC_MALLOC_UNCOLLECTABLE` under `$if gcboehm ?` (`vcalloc` under `-gc none`),
  with matched `C.GC_FREE` (`free` under `-gc none`) in `deleter`. Its `deleter`
  frees only those metadata allocations — never the borrowed tensor buffer.
- **Owning move (`into_dlpack`):** allocates all fallible metadata first via
  nullable `C.GC_MALLOC_UNCOLLECTABLE` under `$if gcboehm ?` (`vcalloc` under
  `-gc none`), then moves the complete `memory.Buffer[T]` (including `raw_base`
  and any `base.resources.Lease`) into the typed uncollectable
  `DLPackOwnedCtx[T]` with generic `dlpack_owned_deleter[T]` and zeroes the
  source `Tensor[T]` at commit. Because the descriptor, arrays, and context
  live in GC-uncollectable, GC-scanned blocks under Boehm GC, neither the
  descriptor nor the moved `Buffer[T]` can be collected after
  `take_managed_ptr()` even when stored only in foreign non-GC memory; `deleter`
  calls `ctx.buf.destroy()` (freeing `raw_base` and closing any budget lease)
  and releases all metadata blocks with matched `C.GC_FREE` / `free`.
- **Foreign adoption & raw views (`unsafe_adopt_dlpack`, `unsafe_view_from_dlpack`):**
  explicitly marked `@[unsafe]`. `storage_elems` is the backing buffer
  capacity in elements of `T` measured from `dl_tensor.data` (byte 0), never
  from `data + byte_offset`.
- **Single consumption (`take_managed_ptr` / `consume_dlpack_copy`):**
  - `take_managed_ptr()` transfers ownership of `&DLManagedTensorVersioned`
    once and marks `cap.consumed = true`. Subsequent calls fail closed with
    `err_already_consumed`. Calling `cap.destroy()` after consumption is a safe
    no-op that preserves `cap.is_consumed() == true`.
  - `consume_dlpack_copy[T]` validates dtype, device, version, layout, and
    completes copying into the newly allocated `Tensor[T]` **before** releasing
    the capsule; on any error, the capsule stays intact and unconsumed.

## Error Teardown & `-gc none` Rules

- Always release returned `IError` values on handled error branches via
  `base.errors.destroy_error(err)` under `-gc none`.
- Every multi-step constructor guards partial allocations with
  `mut ok := false; defer { if !ok { ... } }` so error returns leak 0 bytes.
- `Shape` and `TensorLayout` use explicit scalar fields (`d0..d15`, `s0..s15`)
  rather than `[16]i64` fixed arrays to prevent V 0.5.3 transitive generic
  fixed-array `memdup` leaks (`vlang/v#33697`).
- Index/scale queries used alongside deferred owners (`at_raw_i64`,
  `block_scale`) return 64-bit scalars (`!i64`, `!f64`) to avoid V 0.5.3
  narrow-scalar Result `memdup` leaks (`vlang/v#33658`).
- Never pass anonymous slice literals directly to functions in `-gc none` hot
  paths (prefer `shape_2d`, `at_2d`, or named slices freed via `defer`).
- Concurrency: owning tensors and mutable views are **not** thread-safe for
  concurrent mutation. Read-only `TensorView[T]` values over immutable backing
  storage may be read concurrently provided the owner remains alive and
  unmodified for the duration of all reads.
