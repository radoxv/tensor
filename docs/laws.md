# Mathematical Laws and Reference Oracles

Every law below is exercised by deterministic, fixed-seed native law tests
(`tensor_laws_test.v`, `quantized/quantized_laws_test.v`) using independent
widened reference oracles (never reusing SUT stride/packing code to compute
expectations).

## Root Module `tensor` Laws

| Law | Statement | Domain & Limits |
| --- | --- | --- |
| Shape product boundedness | `numel == prod(dims)` checked against `i64`; `numel == 0` iff any `dim == 0`; rank-0 scalar has `numel == 1` | `0 <= rank <= 16`, `dims[k] >= 0`; non-zero product overflow fails closed (`err_overflow`) |
| Broadcast algebra | `broadcast(a, b) == broadcast(b, a)` (commutativity), `broadcast(a, scalar) == a` (identity), `broadcast(broadcast(a, b), c) == broadcast(a, broadcast(b, c))` (associativity when pairwise valid) | NumPy right-aligned rules; incompatible axes fail (`err_incompatible_broadcast`) |
| Strided bounds soundness | For every valid `TensorLayout` and every logical index `i`, `0 <= min_offset <= offset_of(i) <= max_offset < buf_len` | Holds for arbitrary positive, zero, and negative `i64` strides |
| Transpose & flip involutions | `flip_axis(k).flip_axis(k) == id`; `transpose(p).transpose(inv(p)) == id`; `v.flip_axis(k).at(i) == v.at(dim[k] - 1 - i)` | Valid axis `0 <= k < rank`, valid permutation `p` |
| Reshape refinement | Whenever `v.reshape_view(target)` succeeds, for every flat C-order index `f in [0, numel)`, `reshaped.at(unflat_target(f)) == v.at(unflat_src(f))` | Zero-copy when coalesced strides match; fails closed (`err_non_contiguous`) otherwise |
| Contiguous vs strided op refinement | `sum_f64`, `sum_compensated_f64`, `dot_f64`, `add_into_f64`, `scale_into_f64`, `axpy_into_f64`, `matmul_into_f64` over transposed/sliced/flipped/broadcasted views match independent reference sums/products | Exact bit equality for `.strict` and integer ops; declared IEEE-754 bounds for `.approx` |
| Error atomicity | Any rejected `copy_into`, `add_into_f64`, `scale_into_f64`, `axpy_into_f64`, `matmul_into_f64`, or `consume_dlpack_copy` leaves destination elements and ownership bit-for-bit unchanged | All policy, shape, overlap, dtype, and `.reject` NaN/overflow errors |
| DLPack round-trip | `from_dlpack_copy(export_dlpack_borrowed(v))` and `consume_dlpack_copy(into_dlpack(t))` preserve shape, dtype, and every element value | CPU device, valid supported `DType`, including non-zero offsets and negative strides |

## Submodule `tensor.quantized` Laws

| Law | Statement | Domain & Limits |
| --- | --- | --- |
| Positive reciprocal scale | Every valid `Scale` satisfies `is_finite(s) && s > 0 && is_finite(1.0 / s)` | Zero, negative, non-finite, and reciprocal-overflow denormals fail (`err_invalid_scale`) |
| Quantization error bound | For unclipped finite `x` in `[qmin_real, qmax_real]` under `.nearest_even` / `.nearest_away`, `|dequantize(quantize(x)) - x| <= 0.5 * scale + ulp`; under `.trunc`, `<= scale + ulp` | Clipped values saturate cleanly at `qmin`/`qmax` |
| Exact fixed-point round-trip | For every representable integer `q in [qmin, qmax]`, `quantize(dequantize(q)) == q` | Holds for exact scale multiples within float64 precision |
| Calibration error measurement | `CalibrationReport.max_abs_error`, `mse`, `rmse`, `clipped_count` match independent float64 pass over `dequantize(quantize(samples))` | Non-empty finite sample sets |
| Packed wire round-trip | `decode_packed(pw.encode_bytes())` preserves format, version, block size, shape, every block scale, every packed weight, and CRC32C; any single-bit corruption in header, payload, or trailer fails (`err_corrupt_format` or `err_unsupported_format`) | `q8_0_v1` and `q4_0_v1` including non-multiple tail blocks |
| Overflow-controlled dot refinement | `dot_i8_raw`, `dot_i8_view`, `dot_quantized`, and `dot_packed_quantized` under `.checked_i64` equal independent widened integer dot; `.checked_i32` fails at exact `max_i32 + 1` / `min_i32 - 1` prefix boundaries even when followed by cancellation; `.saturating_i32` matches stepwise clamping count and value bit-exactly across portable (`mask=0`) and host SIMD (`AVX2`) tiers | All `i8`/`u8` affine and symmetric combinations, contiguous/sliced/strided/flipped/broadcast views, and block boundaries up to `4096` / `395,395` elements |
| Histogram clipping calibration | `.histogram_mse` preserves power-of-two scale equivariance, clamps bin means to observed per-bin extrema, and matches exact `.mse_grid` hold-out SQNR within declared bounds; `.histogram_kl` matches closed-form KL minimizers and deterministic tie-break rules on symmetric and signed-affine distributions | Bounded `num_bins` (`[16, 4096]` MSE / `[256, 4096]` KL), `grid_steps in [2, 1024]`, finite non-empty samples |
| Packed GEMV refinement | `gemv_packed_into_f64(out, pw, x)` matches explicit `matmul(pw.unpack_f64(), x)` within declared compensated-accumulation tolerance | Valid 2D `PackedWeights` `[M, K]` and 1D `x[K]` |
