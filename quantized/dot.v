module quantized

import base.errors
import kernels
import kernels.numeric
import math
import memory
import tensor

// AccumPolicy controls signed integer accumulator width and overflow behavior in quantized dot products.
// Zero value .unset fails closed.
pub enum AccumPolicy {
	unset
	checked_i32
	checked_i64
	saturating_i32
}

// QuantizedDotResult holds both the integer accumulator outcome, dequantized f64 product,
// and the number of stepwise clamping events under .saturating_i32.
pub struct QuantizedDotResult {
pub:
	raw_accum      i64
	value          f64
	overflow_count u64
}

// PackedDotResult holds the compensated f64 inner product across differently scaled weight blocks
// and total per-block saturating_i32 clamp events.
pub struct PackedDotResult {
pub:
	value          f64
	overflow_count u64
}

fn checked_add_i64_policy(acc i64, prod i64, accum AccumPolicy) !(i64, u64) {
	match accum {
		.checked_i32 {
			sum := acc + prod
			if sum > i64(max_i32) || sum < i64(min_i32) {
				return errors.new_literal(err_overflow, .invalid_input, 'i32 accumulator overflow')
			}
			return sum, u64(0)
		}
		.checked_i64 {
			if prod > 0 && acc > max_i64 - prod {
				return errors.new_literal(err_overflow, .invalid_input, 'i64 accumulator overflow')
			}
			if prod < 0 && acc < min_i64 - prod {
				return errors.new_literal(err_overflow, .invalid_input, 'i64 accumulator underflow')
			}
			return acc + prod, u64(0)
		}
		.saturating_i32 {
			sum := acc + prod
			if sum > i64(max_i32) {
				return i64(max_i32), u64(1)
			}
			if sum < i64(min_i32) {
				return i64(min_i32), u64(1)
			}
			return sum, u64(0)
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset accum policy')
		}
	}
}

// dot_i8_raw computes the exact or saturating integer dot product sum(a[i] * b[i]) under AccumPolicy.
// Returns QuantizedDotResult with value = f64(raw_accum) and observable overflow_count under .saturating_i32.
pub fn dot_i8_raw(a []i8, b []i8, accum AccumPolicy) !QuantizedDotResult {
	if accum == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset accum policy')
	}
	if a.len != b.len {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'slice length mismatch in dot_i8_raw')
	}
	mut acc := i64(0)
	mut ovf := u64(0)
	for i in 0 .. a.len {
		prod := i64(a[i]) * i64(b[i])
		next_acc, ovf_d := checked_add_i64_policy(acc, prod, accum)!
		acc = next_acc
		ovf += ovf_d
	}
	return QuantizedDotResult{
		raw_accum:      acc
		value:          f64(acc)
		overflow_count: ovf
	}
}

// dot_quantized computes the zero-point-adjusted dot product of two rank-1 per-tensor QuantizedTensors.
pub fn dot_quantized(a &QuantizedTensor, b &QuantizedTensor, accum AccumPolicy) !QuantizedDotResult {
	if accum == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset accum policy')
	}
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	if a.shape().rank() != 1 || b.shape().rank() != 1 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'dot_quantized requires rank-1 tensors')
	}
	if a.granularity() != .per_tensor || b.granularity() != .per_tensor {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'dot_quantized requires per_tensor quantization')
	}
	if a.numel() != b.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'length mismatch in dot_quantized')
	}
	sa := a.scale_at(0)!
	sb := b.scale_at(0)!
	zpa := i64(sa.zero_point())
	zpb := i64(sb.zero_point())
	mut acc := i64(0)
	mut ovf := u64(0)
	n := a.numel()
	for i := u64(0); i < n; i++ {
		qa := a.at_raw_i64(i)! - zpa
		qb := b.at_raw_i64(i)! - zpb
		prod := qa * qb
		next_acc, ovf_d := checked_add_i64_policy(acc, prod, accum)!
		acc = next_acc
		ovf += ovf_d
	}
	// Exact exponent-combined scaling (math.frexp/ldexp) avoids order-dependent intermediate overflow/underflow.
	mut val := 0.0
	if acc != 0 {
		mr, er := math.frexp(f64(acc))
		ma, ea := math.frexp(sa.value())
		mb, eb := math.frexp(sb.value())
		val = math.ldexp(mr * ma * mb, er + ea + eb)
	}
	if !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dot_quantized result')
	}
	return QuantizedDotResult{
		raw_accum:      acc
		value:          val
		overflow_count: ovf
	}
}

// dot_packed_f64 computes the compensated inner product of rank-1 PackedWeights and a CPU TensorView[f64].
pub fn dot_packed_f64(weights &PackedWeights, input tensor.TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	if !weights.is_valid() || !input.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights or input view')
	}
	if !input.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU input view unsupported')
	}
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if weights.shape().rank() != 1 || input.rank() != 1 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'dot_packed_f64 requires rank-1 operands')
	}
	n := weights.numel()
	if n != input.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'length mismatch in dot_packed_f64')
	}
	mut acc := numeric.new_accumulator(nan_policy) or { return translate_lower_error(err) }
	for i := u64(0); i < n; i++ {
		w_val := weights.decode_elem_f64(i)!
		x_val := input.at_1d(i64(i)) or { return translate_lower_error(err) }
		if nan_policy == .reject && !math.is_finite(x_val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input in dot_packed_f64')
		}
		prod := w_val * x_val
		if nan_policy == .reject && !math.is_finite(prod) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in dot_packed_f64')
		}
		acc.add(prod) or { return translate_lower_error(err) }
	}
	sum := acc.sum() or { return translate_lower_error(err) }
	if nan_policy == .reject && !math.is_finite(sum) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sum in dot_packed_f64')
	}
	return sum
}

// dot_packed_quantized computes the blockwise integer-accumulated dot product of rank-1 PackedWeights
// against a rank-1 per-tensor QuantizedTensor under explicit AccumPolicy (reset per block) and NanPolicy.
pub fn dot_packed_quantized(weights &PackedWeights, act &QuantizedTensor, accum AccumPolicy, nan_policy kernels.NanPolicy) !PackedDotResult {
	if !weights.is_valid() || !act.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights or activation')
	}
	if accum == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset accum or nan policy')
	}
	if weights.shape().rank() != 1 || act.shape().rank() != 1 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'dot_packed_quantized requires rank-1 operands')
	}
	if act.granularity() != .per_tensor {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'dot_packed_quantized requires per_tensor activation')
	}
	n := weights.numel()
	if n != act.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'length mismatch in dot_packed_quantized')
	}
	act_scale := act.scale_at(0)!
	act_zp := i64(act_scale.zero_point())
	blk_bytes := pack_block_byte_size(weights.fmt, weights.blk_size)
	mut total_ovf := u64(0)
	mut acc := numeric.new_accumulator(nan_policy) or { return translate_lower_error(err) }
	for b := u64(0); b < weights.blk_count; b++ {
		blk_scale := weights.block_scale(b)!
		boff := int(b * blk_bytes)
		start := b * u64(weights.blk_size)
		mut end := start + u64(weights.blk_size)
		if end > n {
			end = n
		}
		mut blk_acc := i64(0)
		for idx := start; idx < end; idx++ {
			lane := int(idx - start)
			wq := if weights.fmt == .q8_0_v1 {
				byte_val := weights.buf.at(boff + 4 + lane) or {
					return translate_lower_error(err)
				}
				i64(i8(byte_val))
			} else {
				byte_val := weights.buf.at(boff + 4 + lane / 2) or {
					return translate_lower_error(err)
				}
				nib := if (lane & 1) == 0 { byte_val & 0x0f } else { (byte_val >> 4) & 0x0f }
				i64(i32(nib) - 8)
			}
			aq := act.at_raw_i64(idx)! - act_zp
			prod := wq * aq
			next_acc, ovf_d := checked_add_i64_policy(blk_acc, prod, accum)!
			blk_acc = next_acc
			total_ovf += ovf_d
		}
		blk_val := f64(blk_acc) * blk_scale * act_scale.value()
		if nan_policy == .reject && !math.is_finite(blk_val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite block sum in dot_packed_quantized')
		}
		acc.add(blk_val) or { return translate_lower_error(err) }
	}
	val := acc.sum() or { return translate_lower_error(err) }
	if nan_policy == .reject && !math.is_finite(val) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite result in dot_packed_quantized')
	}
	return PackedDotResult{
		value:          val
		overflow_count: total_ovf
	}
}

fn check_gemv_disjoint_f64(out tensor.TensorMutView[f64], x tensor.TensorView[f64]) ! {
	out_v := out.as_view() or { return translate_lower_error(err) }
	if tensor.views_overlap(out_v, x) {
		return errors.new_literal(err_overlap_denied, .conflict, 'gemv output overlaps input view')
	}
}

// gemv_packed_into_f64 computes out = weights @ x for rank-2 PackedWeights [M, K] and rank-1 x [K].
// Error-atomic: preflights validity, shapes, and x finiteness (under .reject) before mutating out.
pub fn gemv_packed_into_f64(mut out tensor.TensorMutView[f64], weights &PackedWeights, x tensor.TensorView[f64], nan_policy kernels.NanPolicy) ! {
	if !weights.is_valid() || !x.is_valid() || !out.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized gemv operand')
	}
	if !out.device().is_cpu() || !x.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU view unsupported in gemv')
	}
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if weights.shape().rank() != 2 || x.rank() != 1 || out.rank() != 1 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'gemv requires 2D weights and 1D x/out')
	}
	m := weights.shape().dim(0) or { return translate_lower_error(err) }
	k := weights.shape().dim(1) or { return translate_lower_error(err) }
	x_len := x.shape().dim(0) or { return translate_lower_error(err) }
	out_len := out.shape().dim(0) or { return translate_lower_error(err) }
	if x_len != k || out_len != m {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'gemv dimension mismatch')
	}
	check_gemv_disjoint_f64(out, x)!
	_ = check_scratch_cap(u64(m), u64(sizeof(f64)))!
	if nan_policy == .reject {
		for c := i64(0); c < k; c++ {
			xv := x.at_1d(c) or { return translate_lower_error(err) }
			if !math.is_finite(xv) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input in gemv')
			}
		}
	}
	if m == 0 {
		return
	}
	mut scratch := memory.buffer[f64](int(m)) or { return translate_lower_error(err) }
	defer {
		scratch.destroy()
	}
	for r := i64(0); r < m; r++ {
		mut acc := numeric.new_accumulator(nan_policy) or { return translate_lower_error(err) }
		row_base := u64(r) * u64(k)
		for c := i64(0); c < k; c++ {
			w_val := weights.decode_elem_f64(row_base + u64(c))!
			x_val := x.at_1d(c) or { return translate_lower_error(err) }
			prod := w_val * x_val
			if nan_policy == .reject && !math.is_finite(prod) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
			}
			acc.add(prod) or { return translate_lower_error(err) }
		}
		row_sum := acc.sum() or { return translate_lower_error(err) }
		if nan_policy == .reject && !math.is_finite(row_sum) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
		}
		scratch.set(int(r), row_sum) or { return translate_lower_error(err) }
	}
	for r := i64(0); r < m; r++ {
		val := scratch.at(int(r)) or { return translate_lower_error(err) }
		out.set_1d(r, val) or { return translate_lower_error(err) }
	}
}
