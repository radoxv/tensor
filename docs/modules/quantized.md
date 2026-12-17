# Module `tensor.quantized` Specification

Import: `import tensor.quantized`

Submodule of `radoxv/tensor` (V6 `tensor.quantized` P2 surface). Provides
explicit-quality compact numeric representations for inference: strictly
positive `Scale` and `QuantParams`, per-tensor and per-channel
`QuantizedTensor`, measured-error `Calibration`, versioned CRC32C-checked
blockwise `PackedWeights` (`q8_0_v1`, `q4_0_v1`), and overflow-controlled
`QuantizedDot` and packed GEMV.

## Error Codes (`66100..66199`)

All errors use `base.errors.new_literal(code, category, msg)` (disjoint from
`tensor` `66000..66099` and lower layers). Lower-layer errors are translated
into this range and released via `errors.destroy_error(err)`:

| Constant | Code | Category | Meaning |
| --- | --- | --- | --- |
| `err_invalid_policy` | `66101` | `invalid_input` | `.unset` policy enum, `.propagate` on float-to-int path, scheme/params mismatch, or invalid `block_size` |
| `err_invalid_scale` | `66102` | `invalid_input` | Non-positive, non-finite, reciprocal-overflowing, or `f32`-underflow/overflow scale |
| `err_invalid_zero_point` | `66103` | `invalid_input` | Zero-point outside quantized integer domain or non-zero under `.symmetric` |
| `err_invalid_shape` | `66104` | `invalid_input` | Invalid shape, invalid per-channel axis, rank-0/empty per-channel axis, or channel count mismatch |
| `err_shape_mismatch` | `66105` | `invalid_input` | Mismatched operand or destination shapes/lengths |
| `err_nan_or_inf` | `66106` | `invalid_input` | Non-finite input or result under `kernels.NanPolicy.reject` |
| `err_overflow` | `66107` | `invalid_input` | Accumulator overflow under `.checked_i32`/`.checked_i64` or byte-size arithmetic overflow |
| `err_uninitialized` | `66108` | `invalid_input` | Zero-value or destroyed `Scale`, `QuantParams`, `QuantizedTensor`, or `PackedWeights` |
| `err_corrupt_format` | `66109` | `corrupt` | Invalid `TXQW` magic, truncated/trailing bytes, non-canonical tail padding, or CRC32C mismatch |
| `err_unsupported_format` | `66110` | `unsupported` | Unknown wire version (`!= 1`) or unsupported `PackFormat` |
| `err_invalid_calibration` | `66111` | `invalid_input` | Empty calibration samples, invalid percentile range, invalid `grid_steps`, or invalid `num_bins` |
| `err_out_of_bounds` | `66112` | `invalid_input` | Element, channel, or block index out of bounds |
| `err_allocation_failed` | `66113` | `unavailable` | Backing `memory.Buffer` allocation failure |
| `err_limit_exceeded` | `66114` | `limit_exceeded` | Validated allocation count/bytes exceed `max_int` |
| `err_overlap_denied` | `66115` | `conflict` | Overlapping output and input physical views (e.g. `gemv_packed_into_f64`) |

## Policies, `Scale`, and `QuantParams` (`quantized/quantized.v`)

- Policies (all zero values are `.unset` and fail closed):
  - `QuantDType`: `.unset`, `.i8`, `.u8`
  - `QuantGranularity`: `.unset`, `.per_tensor`, `.per_channel`
  - `QuantSymmetry`: `.unset`, `.symmetric`, `.affine`
  - `QuantRounding`: `.unset`, `.nearest_even`, `.nearest_away`, `.trunc`
  - Float-to-int quantization, calibration, and packing require
    `kernels.NanPolicy.reject`; `.unset` and `.propagate` fail closed with
    `err_invalid_policy`.
- `QuantScheme`: `{ dtype, granularity, symmetry, rounding, nan_policy, axis }` with `validate() !` and explicit helper constructors:
  `symmetric_i8_scheme`, `affine_i8_scheme`, `affine_u8_scheme`,
  `per_channel_symmetric_i8_scheme`, `per_channel_affine_u8_scheme`.
- `Scale` (stack value, 0 heap allocs):
  - `new_scale(value f64, zero_point i32, dtype QuantDType, symmetry QuantSymmetry) !Scale`
  - Invariant: `math.is_finite(value) && value > 0.0 && math.is_finite(1.0 / value)`.
  - Domain: `.symmetric` requires `.i8` and `zero_point == 0` (`q in [-127, 127]`); `.affine` `.i8` allows `[-128, 127]`; `.affine` `.u8` allows `[0, 255]`.
  - Exact scalar quantization formula (`quantize_scalar`):
    1. Reject non-finite `x` (`err_nan_or_inf`); require `nan_policy == .reject` (`err_invalid_policy`).
    2. Normalize via IEEE-754 division `scaled := x / s.val` (single rounding; never `x * s.inv`).
    3. Apply `rounding` (`nearest_even` tie-to-even, `nearest_away` half-away-from-zero, `trunc` toward zero) **before** adding `zero_point`.
    4. Clamp `rounded + f64(zero_point)` to `[f64(qmin), f64(qmax)]` **in `f64`** before casting to `i32` (0 float-to-int UB).
  - Exact dequantization (`dequantize_scalar`): `(f64(q) - f64(zero_point)) * s.val` (rejects `q` outside `[qmin, qmax]` with `err_out_of_bounds` and non-finite `f64` overflow with `err_nan_or_inf`).
- `QuantParams` (single owner of `memory.Buffer[Scale]`; idempotent `destroy()`):
  - `per_tensor_params(s Scale) !QuantParams`, `per_channel_params(axis int, scales []Scale) !QuantParams`
  - Methods: `destroy()`, `clone()`, `is_valid()`, `granularity()`, `axis()`, `channel_count()`, `scale_at(ch int) !Scale`, `dtype()`, `symmetry()`.

## `QuantizedTensor` (`quantized/quantized.v`)

- Single owner of backing `memory.Buffer[u8]` (optional when `numel == 0`) + deep-copied owned `QuantParams`; idempotent `destroy()`.
- Constructors (`quantize_f64`, `quantize_f32`, `from_raw_i8`, `from_raw_u8`) verify that `params` matches `scheme` (`dtype`, `symmetry`, `granularity`, `axis`) — failing with `err_invalid_policy` on mismatch — and clone `params` into the returned owner.
- Methods: `destroy()`, `clone()`, `is_valid()`, `shape()`, `numel()`, `dtype()`, `scheme()`, `granularity()`, `channel_count()`, `scale_at(ch int) !Scale`, `at_i8`, `at_u8`, `at_raw_i64` (widened `i64`, avoiding `vlang/v#33658`), `dequantize_at`, `dequantize_into_f64`, `dequantize_into_f32`, `dequantize_f64`.

## `Calibration` (`quantized/calibration.v`)

- `CalibrationMethod`: `.unset`, `.absmax`, `.minmax`, `.percentile`, `.mse_grid`, `.histogram_mse`, `.histogram_kl`.
- Bounded bin constants: `hist_mse_min_bins = 16`, `hist_kl_min_bins = 256`, `hist_max_bins = 4096`.
- `CalibrationConfig`: `{ method, scheme, min_scale, percentile_lo, percentile_hi, grid_steps, num_bins }` with `validate() !`:
  - `scheme.validate()` (including `nan_policy == .reject`), `min_scale > 0.0` finite with finite `1.0 / min_scale`.
  - `.percentile`: `0.0 <= percentile_lo < percentile_hi <= 100.0`; linear interpolation on sorted samples (`N=1` returns `sorted[0]`).
  - `.mse_grid`: `2 <= grid_steps <= 1024`; evaluates exact `O(G * N)` MSE over linearly spaced shrink factors in `[0.5, 1.0]` with deterministic tie-breaking favoring the larger factor (less clipping). Preserved unchanged.
  - `.histogram_mse`: `16 <= num_bins <= 4096` and `2 <= grid_steps <= 1024`; builds exact per-bin `(count, mean)` moments clamped to observed per-bin `[min, max]` in a single `O(N)` pass (switching to Welford online mean whenever `f64(samples.len) * absmax` is non-finite, and half-scaled indexing when `hi - lo` overflows `f64`), compresses to non-empty bins, and evaluates deduplicated sorted linear and occupied-bin-mean candidate thresholds via exact power-of-two normalized compensated `kernels.numeric.Accumulator` (preventing residual-square underflow/overflow across extreme scales) in `O(G * B)` with ascending `<=` tie-breaking (larger threshold / less clipping wins). Works uniformly across `.symmetric`/`.affine`, `.i8`/`.u8`, all `QuantRounding` modes, and spiky/ReLU or smooth distributions.
  - `.histogram_kl`: `256 <= num_bins <= 4096` and `2 <= grid_steps <= 1024`; builds a single-pass `num_bins` histogram and evaluates ascending candidate cutoffs `t in [q_bins, num_bins]` (`q_bins = 128` for `.symmetric` `.i8`, `256` for `.affine` `.i8`/`.u8`) using proportional-overlap coarse-bin merging (`P` folds clipped tail into boundary bins while `Q` merges unclipped interior mass and expands over active `P` bins) with `<=` tie-breaking favoring larger `t`. For `.affine` schemes (`q_bins = 256`), `num_bins == 256` evaluates only the unclipped full-range candidate `t = 256`; pass `num_bins >= 512` (e.g. `2048`/`4096`) to enable clipping search. Best suited for smooth continuous activations with rare extreme outliers (choose `num_bins >= q_bins * (max_outlier / body_range)`); prefer `.histogram_mse` for distributions with large Dirac point-masses such as exact-zero ReLU spikes.
  - Affine `.minmax` / `.percentile` / histogram methods preserve `0.0` in the fitted range (`lo = min(lo, 0.0)`, `hi = max(hi, 0.0)`) so constant non-zero batches (e.g. `[5, 5, 5]`) get scale `5 / 255` (`max_abs_error == 0.0` under `.nearest_even`/`.nearest_away`; under `.trunc`, IEEE division rounding of `c / (c / qmax)` may yield `qmax` or `qmax - 1`) while all-zero batches (`[0, 0]`) use explicit `min_scale` (`err_invalid_scale` if `min_scale <= 0.0`).
- `CalibrationReport`: `{ sample_count, clipped_count, min_val, max_val, max_abs_error, mse, rmse, sqnr_db }`.
  - Always measures actual round-trip quantization error over the samples via `kernels.numeric.Accumulator`.
  - `sqnr_db`: `+Inf` if residual energy is `0.0` and signal energy `> 0.0`, `0.0` if both are `0.0`, else `10 * log10(signal_energy / residual_energy)` (preserving finite SQNR even when reported `mse` underflows to `0.0`).
- Functions: `calibrate_f64`, `calibrate_f32`, `calibrate_tensor_f64` (per-channel requires `rank > 0`, valid `axis`, non-empty tensor; computes report before constructing owned `QuantParams` for 0-leak `-gc none` execution).

## Versioned Blockwise `PackedWeights` (`quantized/pack.v`)

- `PackFormat`: `.unset`, `.q8_0_v1`, `.q4_0_v1`.
- `PackConfig`: `{ format, block_size, rounding, nan_policy, min_scale }` with `validate() !`:
  - `2 <= block_size <= 4096` (even required for `q4_0_v1`), `nan_policy == .reject`, and `min_scale` strictly positive/finite with finite reciprocal **after narrowing to `f32`** (else `err_invalid_scale`).
- Exact v1 encoding specification (flat logical C-order traversal across `0..numel-1`; `block_count = 0` if `numel == 0`, else `1 + (numel - 1) / u64(block_size)`):
  - **`q8_0_v1`** (block size in bytes = `4 + block_size`): `[0..4]` little-endian IEEE-754 `f32` scale `s32 = f32(max(absmax / 127.0, min_scale))` (checked positive/finite with finite reciprocal), followed by `block_size` signed `i8` values quantized with `f64(s32)` in `[-127, 127]`. Canonical tail padding beyond `numel` is `i8(0)` (`0x00`).
  - **`q4_0_v1`** (block size in bytes = `4 + block_size / 2`): `[0..4]` little-endian IEEE-754 `f32` scale `s32 = f32(max(absmax / 7.0, min_scale))`, followed by `block_size / 2` bytes packing symmetric `q in [-7, 7]` biased by `+8` into `[1..15]` (numerical zero = `8`; nibble `0` accepted on decode as `-8`). Within each byte `b`, **low nibble (`b & 0x0F`) holds even element `2*j`** and **high nibble (`(b >> 4) & 0x0F`) holds odd element `2*j + 1`**. Canonical tail padding beyond `numel` is nibble `8` (numerical zero).
  - `pack_quantized` dequantizes `q` in logical C-order (uniformly handling symmetric/affine and per-tensor/per-channel sources) and packs using `cfg`.
- Wire format (`pack_format_version = 1`, all integers little-endian):
  - `[0..4]` magic `'TXQW'`
  - `[4..6]` version (`u16` = 1)
  - `[6..8]` format (`u16`: 1 = `q8_0_v1`, 2 = `q4_0_v1`)
  - `[8..12]` `block_size` (`u32`)
  - `[12..16]` `rank` (`u32`, `<= tensor.max_rank`)
  - `[16..16+8*rank]` `dims` (`i64`)
  - `[payload]` `block_count * block_byte_size` bytes
  - `[last 4]` `crc32c` (`u32` via `kernels.bits.crc32c` over `[0..len-4]`)
- `decode_packed` error precedence: (1) header `< 16` or bad magic -> `err_corrupt_format`; (2) unknown version or format -> `err_unsupported_format`; (3) invalid `block_size`/`rank`/dims/shape/exact total length mismatch (truncation or trailing bytes) -> `err_corrupt_format` (or `err_overflow`); (4) CRC32C mismatch -> `err_corrupt_format`; (5) per-block non-positive/non-finite/reciprocal-overflow `f32` scale -> `err_invalid_scale`; (6) non-canonical tail padding -> `err_corrupt_format`.
- Methods: `destroy()`, `is_valid()`, `format()`, `format_version()`, `block_size()`, `block_count()`, `shape()`, `numel()`, `payload_bytes()`, `encoded_size_bytes()`, `block_scale(block_idx u64) !f64` (losslessly widened `f32`), `crc32c()`, `unpack_into_f64`, `unpack_f64`, `encode_bytes`, `encode_into`.

## Overflow-Controlled `QuantizedDot` & GEMV (`quantized/dot.v`, `quantized/dot_i8_simd.h`)

- `AccumPolicy`: `.unset`, `.checked_i32`, `.checked_i64`, `.saturating_i32`.
  - Prefix/stepwise checking: widens operands to `i64` before zero-point subtraction and multiplication; checks signed addition against `[min_i32, max_i32]` / `[min_i64, max_i64]` **before** every step (no signed overflow UB).
  - Widening `i8 × i8 -> i64` fast path (`dot_i8_raw`, contiguous `dot_i8_view`, symmetric-`i8` `dot_quantized`, and `.q8_0_v1` symmetric-`i8` `dot_packed_quantized`): accumulates blocks of `<= 65536` elements into `i32` (dispatched via `kernels.cpu.host_dispatch_mask()` to AVX2 `vpmaddwd` under GCC/Clang x86-64, or auto-vectorizable portable `i32` block loop otherwise) and widens every block sum to `i64` (zero `i32` wrap at arbitrary lengths). For `.checked_i32` and `.saturating_i32`, a prefix-safe headroom certificate `chunk <= min(max_i32 - acc, acc - min_i32) / 16384` guarantees every intermediate prefix stays within `[min_i32, max_i32]`; within `32 * 16384 = 524,288` of either endpoint, execution drops to exact element-wise scalar checking so prefix overflow followed by cancellation is never masked and `.saturating_i32` clamp counts match scalar bit-exactly.
  - Under `.saturating_i32`, each clamping step saturates to `max_i32`/`min_i32` and increments `overflow_count`.
- `QuantizedDotResult`: `{ raw_accum i64, value f64, overflow_count u64 }`.
- `PackedDotResult`: `{ value f64, overflow_count u64 }` (integer accumulator resets per block; scaled block sums accumulate via `kernels.numeric.Accumulator`).
- Functions:
  - `dot_i8_raw(a []i8, b []i8, accum AccumPolicy) !QuantizedDotResult`
  - `dot_i8_view(a tensor.TensorView[i8], b tensor.TensorView[i8], accum AccumPolicy) !QuantizedDotResult` (contiguous fast path including sliced offsets + strided/flipped/zero-stride-broadcast support)
  - `dot_quantized(a &QuantizedTensor, b &QuantizedTensor, accum AccumPolicy) !QuantizedDotResult`
  - `dot_packed_f64(weights &PackedWeights, input tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64`
  - `dot_packed_quantized(weights &PackedWeights, act &QuantizedTensor, accum AccumPolicy, nan_policy kernels.NanPolicy) !PackedDotResult`
  - `gemv_packed_into_f64(mut out tensor.TensorMutView[f64], weights &PackedWeights, x tensor.TensorView[f64], nan_policy kernels.NanPolicy) !` (strict error atomicity including late-row result overflow under `.reject`)
