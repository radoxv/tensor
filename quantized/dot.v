module quantized

import base.errors
import kernels
import kernels.numeric
import math
import math.bits as mbits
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

const gemv_x_scratch_max_elems = i64(1048576)

@[inline]
fn read_f32_scale_raw(ptr &u8, byte_off u64) f64 {
	b0 := u32(unsafe { ptr[byte_off] })
	b1 := u32(unsafe { ptr[byte_off + 1] })
	b2 := u32(unsafe { ptr[byte_off + 2] })
	b3 := u32(unsafe { ptr[byte_off + 3] })
	return f64(mbits.f32_from_bits(b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)))
}

// gemv_q8_row_reject computes one row of a .q8_0_v1 packed GEMV with in-register dequantization
// and a single Neumaier compensated accumulator across cross-row block boundaries.
fn gemv_q8_row_reject(w_ptr &u8, x_ptr &f64, max_abs_x f64, row_base u64, k i64, blk_size u32, blk_bytes u64) !f64 {
	blk_u64 := u64(blk_size)
	mut bidx := row_base / blk_u64
	mut lane := int(row_base % blk_u64)
	mut s := 0.0
	mut comp := 0.0
	mut c := i64(0)
	for c < k {
		rem_row := k - c
		rem_blk := i64(blk_size) - i64(lane)
		chunk := if rem_row < rem_blk { rem_row } else { rem_blk }
		boff := bidx * blk_bytes
		sc := read_f32_scale_raw(w_ptr, boff)
		pay_off := boff + u64(4) + u64(lane)
		// Blockwise overflow-free certificate: chunk <= 4096, |q| <= 128, so
		// |prod| <= 1e300, |s| <= 1.41e304, |comp| <= 1.01e304, |s + comp| << max_f64.
		// Inside this certified finite range, branchless Knuth TwoSum produces the exact
		// same IEEE-754 rounding error as Neumaier without math.abs branches.
		if (128.0 * sc) * max_abs_x <= 1e300 && s >= -1e304 && s <= 1e304 && comp >= -1e304
			&& comp <= 1e304 {
			for j := i64(0); j < chunk; j++ {
				q := f64(i8(unsafe { w_ptr[pay_off + u64(j)] }))
				prod := (q * sc) * unsafe { x_ptr[c + j] }
				t := s + prod
				v := t - s
				comp += (s - (t - v)) + (prod - v)
				s = t
			}
		} else {
			for j := i64(0); j < chunk; j++ {
				q := f64(i8(unsafe { w_ptr[pay_off + u64(j)] }))
				prod := (q * sc) * unsafe { x_ptr[c + j] }
				if !math.is_finite(prod) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				t := s + prod
				if !math.is_finite(t) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				comp += if math.abs(s) >= math.abs(prod) {
					(s - t) + prod
				} else {
					(prod - t) + s
				}
				s = t
				if !math.is_finite(s + comp) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
			}
		}
		c += chunk
		bidx++
		lane = 0
	}
	row_sum := s + comp
	if !math.is_finite(row_sum) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
	}
	return row_sum
}

// gemv_q4_row_reject computes one row of a .q4_0_v1 packed GEMV with in-register nibble
// dequantization (low nibble even, high nibble odd, bias -8) handling arbitrary cross-row
// block boundaries and odd starting nibble parity.
fn gemv_q4_row_reject(w_ptr &u8, x_ptr &f64, max_abs_x f64, row_base u64, k i64, blk_size u32, blk_bytes u64) !f64 {
	blk_u64 := u64(blk_size)
	mut bidx := row_base / blk_u64
	mut lane := int(row_base % blk_u64)
	mut s := 0.0
	mut comp := 0.0
	mut c := i64(0)
	for c < k {
		rem_row := k - c
		rem_blk := i64(blk_size) - i64(lane)
		chunk := if rem_row < rem_blk { rem_row } else { rem_blk }
		boff := bidx * blk_bytes
		sc := read_f32_scale_raw(w_ptr, boff)
		mut cur_lane := lane
		mut cur_c := c
		mut rem := chunk
		if (8.0 * sc) * max_abs_x <= 1e300 && s >= -1e304 && s <= 1e304 && comp >= -1e304
			&& comp <= 1e304 {
			if (cur_lane & 1) == 1 {
				bv := unsafe { w_ptr[boff + u64(4) + u64(cur_lane >> 1)] }
				prod := (f64(i32((bv >> 4) & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c] }
				t := s + prod
				v := t - s
				comp += (s - (t - v)) + (prod - v)
				s = t
				cur_lane++
				cur_c++
				rem--
			}
			mut byte_off := boff + u64(4) + u64(cur_lane >> 1)
			for rem >= 2 {
				bv := unsafe { w_ptr[byte_off] }
				p0 := (f64(i32(bv & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c] }
				t0 := s + p0
				v0 := t0 - s
				comp += (s - (t0 - v0)) + (p0 - v0)
				s = t0
				p1 := (f64(i32((bv >> 4) & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c + 1] }
				t1 := s + p1
				v1 := t1 - s
				comp += (s - (t1 - v1)) + (p1 - v1)
				s = t1
				byte_off++
				cur_c += 2
				rem -= 2
			}
			if rem == 1 {
				bv := unsafe { w_ptr[byte_off] }
				p0 := (f64(i32(bv & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c] }
				t0 := s + p0
				v0 := t0 - s
				comp += (s - (t0 - v0)) + (p0 - v0)
				s = t0
			}
		} else {
			if (cur_lane & 1) == 1 {
				bv := unsafe { w_ptr[boff + u64(4) + u64(cur_lane >> 1)] }
				prod := (f64(i32((bv >> 4) & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c] }
				if !math.is_finite(prod) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				t := s + prod
				if !math.is_finite(t) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				comp += if math.abs(s) >= math.abs(prod) {
					(s - t) + prod
				} else {
					(prod - t) + s
				}
				s = t
				if !math.is_finite(s + comp) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				cur_lane++
				cur_c++
				rem--
			}
			mut byte_off := boff + u64(4) + u64(cur_lane >> 1)
			for rem >= 2 {
				bv := unsafe { w_ptr[byte_off] }
				p0 := (f64(i32(bv & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c] }
				if !math.is_finite(p0) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				t0 := s + p0
				if !math.is_finite(t0) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				comp += if math.abs(s) >= math.abs(p0) {
					(s - t0) + p0
				} else {
					(p0 - t0) + s
				}
				s = t0
				if !math.is_finite(s + comp) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				p1 := (f64(i32((bv >> 4) & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c + 1] }
				if !math.is_finite(p1) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				t1 := s + p1
				if !math.is_finite(t1) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				comp += if math.abs(s) >= math.abs(p1) {
					(s - t1) + p1
				} else {
					(p1 - t1) + s
				}
				s = t1
				if !math.is_finite(s + comp) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				byte_off++
				cur_c += 2
				rem -= 2
			}
			if rem == 1 {
				bv := unsafe { w_ptr[byte_off] }
				p0 := (f64(i32(bv & 0x0f) - 8) * sc) * unsafe { x_ptr[cur_c] }
				if !math.is_finite(p0) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				t0 := s + p0
				if !math.is_finite(t0) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				comp += if math.abs(s) >= math.abs(p0) {
					(s - t0) + p0
				} else {
					(p0 - t0) + s
				}
				s = t0
				if !math.is_finite(s + comp) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
			}
		}
		c += chunk
		bidx++
		lane = 0
	}
	row_sum := s + comp
	if !math.is_finite(row_sum) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
	}
	return row_sum
}

// gemv_q8_4rows_aligned_reject tiles 4 block-aligned rows sharing x loads and hiding Neumaier latency.
fn gemv_q8_4rows_aligned_reject(w_ptr &u8, x_ptr &f64, s_ptr &f64, max_abs_x f64, r_start i64, blocks_per_row u64, blk_size u32, blk_bytes u64) ! {
	b0 := u64(r_start) * blocks_per_row
	b1 := b0 + blocks_per_row
	b2 := b1 + blocks_per_row
	b3 := b2 + blocks_per_row
	mut s0 := 0.0
	mut c0 := 0.0
	mut s1 := 0.0
	mut c1 := 0.0
	mut s2 := 0.0
	mut c2 := 0.0
	mut s3 := 0.0
	mut c3 := 0.0
	bsz := int(blk_size)
	for br := u64(0); br < blocks_per_row; br++ {
		bo0 := (b0 + br) * blk_bytes
		bo1 := (b1 + br) * blk_bytes
		bo2 := (b2 + br) * blk_bytes
		bo3 := (b3 + br) * blk_bytes
		sc0 := read_f32_scale_raw(w_ptr, bo0)
		sc1 := read_f32_scale_raw(w_ptr, bo1)
		sc2 := read_f32_scale_raw(w_ptr, bo2)
		sc3 := read_f32_scale_raw(w_ptr, bo3)
		p0 := bo0 + u64(4)
		p1 := bo1 + u64(4)
		p2 := bo2 + u64(4)
		p3 := bo3 + u64(4)
		col_base := i64(br) * i64(blk_size)
		mut max_sc := if sc0 > sc1 { sc0 } else { sc1 }
		if sc2 > max_sc {
			max_sc = sc2
		}
		if sc3 > max_sc {
			max_sc = sc3
		}
		if (128.0 * max_sc) * max_abs_x <= 1e300 && s0 >= -1e304 && s0 <= 1e304 && c0 >= -1e304
			&& c0 <= 1e304 && s1 >= -1e304 && s1 <= 1e304 && c1 >= -1e304 && c1 <= 1e304
			&& s2 >= -1e304 && s2 <= 1e304 && c2 >= -1e304 && c2 <= 1e304 && s3 >= -1e304
			&& s3 <= 1e304 && c3 >= -1e304 && c3 <= 1e304 {
			for lane := 0; lane < bsz; lane++ {
				xv := unsafe { x_ptr[col_base + i64(lane)] }
				pr0 := (f64(i8(unsafe { w_ptr[p0 + u64(lane)] })) * sc0) * xv
				pr1 := (f64(i8(unsafe { w_ptr[p1 + u64(lane)] })) * sc1) * xv
				pr2 := (f64(i8(unsafe { w_ptr[p2 + u64(lane)] })) * sc2) * xv
				pr3 := (f64(i8(unsafe { w_ptr[p3 + u64(lane)] })) * sc3) * xv
				t0 := s0 + pr0
				v0 := t0 - s0
				c0 += (s0 - (t0 - v0)) + (pr0 - v0)
				s0 = t0
				t1 := s1 + pr1
				v1 := t1 - s1
				c1 += (s1 - (t1 - v1)) + (pr1 - v1)
				s1 = t1
				t2 := s2 + pr2
				v2 := t2 - s2
				c2 += (s2 - (t2 - v2)) + (pr2 - v2)
				s2 = t2
				t3 := s3 + pr3
				v3 := t3 - s3
				c3 += (s3 - (t3 - v3)) + (pr3 - v3)
				s3 = t3
			}
		} else {
			for lane := 0; lane < bsz; lane++ {
				xv := unsafe { x_ptr[col_base + i64(lane)] }
				pr0 := (f64(i8(unsafe { w_ptr[p0 + u64(lane)] })) * sc0) * xv
				pr1 := (f64(i8(unsafe { w_ptr[p1 + u64(lane)] })) * sc1) * xv
				pr2 := (f64(i8(unsafe { w_ptr[p2 + u64(lane)] })) * sc2) * xv
				pr3 := (f64(i8(unsafe { w_ptr[p3 + u64(lane)] })) * sc3) * xv
				if !math.is_finite(pr0) || !math.is_finite(pr1) || !math.is_finite(pr2)
					|| !math.is_finite(pr3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				t0 := s0 + pr0
				t1 := s1 + pr1
				t2 := s2 + pr2
				t3 := s3 + pr3
				if !math.is_finite(t0) || !math.is_finite(t1) || !math.is_finite(t2)
					|| !math.is_finite(t3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				c0 += if math.abs(s0) >= math.abs(pr0) { (s0 - t0) + pr0 } else { (pr0 - t0) + s0 }
				c1 += if math.abs(s1) >= math.abs(pr1) { (s1 - t1) + pr1 } else { (pr1 - t1) + s1 }
				c2 += if math.abs(s2) >= math.abs(pr2) { (s2 - t2) + pr2 } else { (pr2 - t2) + s2 }
				c3 += if math.abs(s3) >= math.abs(pr3) { (s3 - t3) + pr3 } else { (pr3 - t3) + s3 }
				s0 = t0
				s1 = t1
				s2 = t2
				s3 = t3
				if !math.is_finite(s0 + c0) || !math.is_finite(s1 + c1) || !math.is_finite(s2 + c2)
					|| !math.is_finite(s3 + c3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
			}
		}
	}
	res0 := s0 + c0
	res1 := s1 + c1
	res2 := s2 + c2
	res3 := s3 + c3
	if !math.is_finite(res0) || !math.is_finite(res1) || !math.is_finite(res2)
		|| !math.is_finite(res3) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
	}
	unsafe {
		s_ptr[r_start] = res0
		s_ptr[r_start + 1] = res1
		s_ptr[r_start + 2] = res2
		s_ptr[r_start + 3] = res3
	}
}

// gemv_q4_4rows_aligned_reject tiles 4 block-aligned q4_0_v1 rows decoding 2 nibbles per byte load.
fn gemv_q4_4rows_aligned_reject(w_ptr &u8, x_ptr &f64, s_ptr &f64, max_abs_x f64, r_start i64, blocks_per_row u64, blk_size u32, blk_bytes u64) ! {
	b0 := u64(r_start) * blocks_per_row
	b1 := b0 + blocks_per_row
	b2 := b1 + blocks_per_row
	b3 := b2 + blocks_per_row
	mut s0 := 0.0
	mut c0 := 0.0
	mut s1 := 0.0
	mut c1 := 0.0
	mut s2 := 0.0
	mut c2 := 0.0
	mut s3 := 0.0
	mut c3 := 0.0
	half := int(blk_size >> 1)
	for br := u64(0); br < blocks_per_row; br++ {
		bo0 := (b0 + br) * blk_bytes
		bo1 := (b1 + br) * blk_bytes
		bo2 := (b2 + br) * blk_bytes
		bo3 := (b3 + br) * blk_bytes
		sc0 := read_f32_scale_raw(w_ptr, bo0)
		sc1 := read_f32_scale_raw(w_ptr, bo1)
		sc2 := read_f32_scale_raw(w_ptr, bo2)
		sc3 := read_f32_scale_raw(w_ptr, bo3)
		p0 := bo0 + u64(4)
		p1 := bo1 + u64(4)
		p2 := bo2 + u64(4)
		p3 := bo3 + u64(4)
		col_base := i64(br) * i64(blk_size)
		mut max_sc := if sc0 > sc1 { sc0 } else { sc1 }
		if sc2 > max_sc {
			max_sc = sc2
		}
		if sc3 > max_sc {
			max_sc = sc3
		}
		if (8.0 * max_sc) * max_abs_x <= 1e300 && s0 >= -1e304 && s0 <= 1e304 && c0 >= -1e304
			&& c0 <= 1e304 && s1 >= -1e304 && s1 <= 1e304 && c1 >= -1e304 && c1 <= 1e304
			&& s2 >= -1e304 && s2 <= 1e304 && c2 >= -1e304 && c2 <= 1e304 && s3 >= -1e304
			&& s3 <= 1e304 && c3 >= -1e304 && c3 <= 1e304 {
			for bi := 0; bi < half; bi++ {
				bv0 := unsafe { w_ptr[p0 + u64(bi)] }
				bv1 := unsafe { w_ptr[p1 + u64(bi)] }
				bv2 := unsafe { w_ptr[p2 + u64(bi)] }
				bv3 := unsafe { w_ptr[p3 + u64(bi)] }
				xv0 := unsafe { x_ptr[col_base + i64(bi * 2)] }
				xv1 := unsafe { x_ptr[col_base + i64(bi * 2 + 1)] }

				pr0 := (f64(i32(bv0 & 0x0f) - 8) * sc0) * xv0
				pr1 := (f64(i32(bv1 & 0x0f) - 8) * sc1) * xv0
				pr2 := (f64(i32(bv2 & 0x0f) - 8) * sc2) * xv0
				pr3 := (f64(i32(bv3 & 0x0f) - 8) * sc3) * xv0
				t0 := s0 + pr0
				v0 := t0 - s0
				c0 += (s0 - (t0 - v0)) + (pr0 - v0)
				s0 = t0
				t1 := s1 + pr1
				v1 := t1 - s1
				c1 += (s1 - (t1 - v1)) + (pr1 - v1)
				s1 = t1
				t2 := s2 + pr2
				v2 := t2 - s2
				c2 += (s2 - (t2 - v2)) + (pr2 - v2)
				s2 = t2
				t3 := s3 + pr3
				v3 := t3 - s3
				c3 += (s3 - (t3 - v3)) + (pr3 - v3)
				s3 = t3

				qr0 := (f64(i32((bv0 >> 4) & 0x0f) - 8) * sc0) * xv1
				qr1 := (f64(i32((bv1 >> 4) & 0x0f) - 8) * sc1) * xv1
				qr2 := (f64(i32((bv2 >> 4) & 0x0f) - 8) * sc2) * xv1
				qr3 := (f64(i32((bv3 >> 4) & 0x0f) - 8) * sc3) * xv1
				u0 := s0 + qr0
				w0 := u0 - s0
				c0 += (s0 - (u0 - w0)) + (qr0 - w0)
				s0 = u0
				u1 := s1 + qr1
				w1 := u1 - s1
				c1 += (s1 - (u1 - w1)) + (qr1 - w1)
				s1 = u1
				u2 := s2 + qr2
				w2 := u2 - s2
				c2 += (s2 - (u2 - w2)) + (qr2 - w2)
				s2 = u2
				u3 := s3 + qr3
				w3 := u3 - s3
				c3 += (s3 - (u3 - w3)) + (qr3 - w3)
				s3 = u3
			}
		} else {
			for bi := 0; bi < half; bi++ {
				bv0 := unsafe { w_ptr[p0 + u64(bi)] }
				bv1 := unsafe { w_ptr[p1 + u64(bi)] }
				bv2 := unsafe { w_ptr[p2 + u64(bi)] }
				bv3 := unsafe { w_ptr[p3 + u64(bi)] }
				xv0 := unsafe { x_ptr[col_base + i64(bi * 2)] }
				xv1 := unsafe { x_ptr[col_base + i64(bi * 2 + 1)] }

				pr0 := (f64(i32(bv0 & 0x0f) - 8) * sc0) * xv0
				pr1 := (f64(i32(bv1 & 0x0f) - 8) * sc1) * xv0
				pr2 := (f64(i32(bv2 & 0x0f) - 8) * sc2) * xv0
				pr3 := (f64(i32(bv3 & 0x0f) - 8) * sc3) * xv0
				if !math.is_finite(pr0) || !math.is_finite(pr1) || !math.is_finite(pr2)
					|| !math.is_finite(pr3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				t0 := s0 + pr0
				t1 := s1 + pr1
				t2 := s2 + pr2
				t3 := s3 + pr3
				if !math.is_finite(t0) || !math.is_finite(t1) || !math.is_finite(t2)
					|| !math.is_finite(t3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				c0 += if math.abs(s0) >= math.abs(pr0) { (s0 - t0) + pr0 } else { (pr0 - t0) + s0 }
				c1 += if math.abs(s1) >= math.abs(pr1) { (s1 - t1) + pr1 } else { (pr1 - t1) + s1 }
				c2 += if math.abs(s2) >= math.abs(pr2) { (s2 - t2) + pr2 } else { (pr2 - t2) + s2 }
				c3 += if math.abs(s3) >= math.abs(pr3) { (s3 - t3) + pr3 } else { (pr3 - t3) + s3 }
				s0 = t0
				s1 = t1
				s2 = t2
				s3 = t3
				if !math.is_finite(s0 + c0) || !math.is_finite(s1 + c1) || !math.is_finite(s2 + c2)
					|| !math.is_finite(s3 + c3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}

				qr0 := (f64(i32((bv0 >> 4) & 0x0f) - 8) * sc0) * xv1
				qr1 := (f64(i32((bv1 >> 4) & 0x0f) - 8) * sc1) * xv1
				qr2 := (f64(i32((bv2 >> 4) & 0x0f) - 8) * sc2) * xv1
				qr3 := (f64(i32((bv3 >> 4) & 0x0f) - 8) * sc3) * xv1
				if !math.is_finite(qr0) || !math.is_finite(qr1) || !math.is_finite(qr2)
					|| !math.is_finite(qr3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
				}
				u0 := s0 + qr0
				u1 := s1 + qr1
				u2 := s2 + qr2
				u3 := s3 + qr3
				if !math.is_finite(u0) || !math.is_finite(u1) || !math.is_finite(u2)
					|| !math.is_finite(u3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
				c0 += if math.abs(s0) >= math.abs(qr0) { (s0 - u0) + qr0 } else { (qr0 - u0) + s0 }
				c1 += if math.abs(s1) >= math.abs(qr1) { (s1 - u1) + qr1 } else { (qr1 - u1) + s1 }
				c2 += if math.abs(s2) >= math.abs(qr2) { (s2 - u2) + qr2 } else { (qr2 - u2) + s2 }
				c3 += if math.abs(s3) >= math.abs(qr3) { (s3 - u3) + qr3 } else { (qr3 - u3) + s3 }
				s0 = u0
				s1 = u1
				s2 = u2
				s3 = u3
				if !math.is_finite(s0 + c0) || !math.is_finite(s1 + c1) || !math.is_finite(s2 + c2)
					|| !math.is_finite(s3 + c3) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
				}
			}
		}
	}
	res0 := s0 + c0
	res1 := s1 + c1
	res2 := s2 + c2
	res3 := s3 + c3
	if !math.is_finite(res0) || !math.is_finite(res1) || !math.is_finite(res2)
		|| !math.is_finite(res3) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
	}
	unsafe {
		s_ptr[r_start] = res0
		s_ptr[r_start + 1] = res1
		s_ptr[r_start + 2] = res2
		s_ptr[r_start + 3] = res3
	}
}

fn gemv_q8_row_propagate(w_ptr &u8, x_ptr &f64, row_base u64, k i64, blk_size u32, blk_bytes u64) !f64 {
	mut acc := numeric.new_accumulator(.propagate) or { return translate_lower_error(err) }
	blk_u64 := u64(blk_size)
	mut bidx := row_base / blk_u64
	mut lane := int(row_base % blk_u64)
	mut c := i64(0)
	for c < k {
		rem_row := k - c
		rem_blk := i64(blk_size) - i64(lane)
		chunk := if rem_row < rem_blk { rem_row } else { rem_blk }
		boff := bidx * blk_bytes
		sc := read_f32_scale_raw(w_ptr, boff)
		pay_off := boff + u64(4) + u64(lane)
		for j := i64(0); j < chunk; j++ {
			q := f64(i8(unsafe { w_ptr[pay_off + u64(j)] }))
			prod := (q * sc) * unsafe { x_ptr[c + j] }
			acc.add(prod) or { return translate_lower_error(err) }
		}
		c += chunk
		bidx++
		lane = 0
	}
	return acc.sum() or { return translate_lower_error(err) }
}

fn gemv_q4_row_propagate(w_ptr &u8, x_ptr &f64, row_base u64, k i64, blk_size u32, blk_bytes u64) !f64 {
	mut acc := numeric.new_accumulator(.propagate) or { return translate_lower_error(err) }
	blk_u64 := u64(blk_size)
	mut bidx := row_base / blk_u64
	mut lane := int(row_base % blk_u64)
	mut c := i64(0)
	for c < k {
		rem_row := k - c
		rem_blk := i64(blk_size) - i64(lane)
		chunk := if rem_row < rem_blk { rem_row } else { rem_blk }
		boff := bidx * blk_bytes
		sc := read_f32_scale_raw(w_ptr, boff)
		mut cur_lane := lane
		mut cur_c := c
		mut rem := chunk
		if (cur_lane & 1) == 1 {
			bv := unsafe { w_ptr[boff + u64(4) + u64(cur_lane >> 1)] }
			q := f64(i32((bv >> 4) & 0x0f) - 8)
			acc.add((q * sc) * unsafe { x_ptr[cur_c] }) or { return translate_lower_error(err) }
			cur_lane++
			cur_c++
			rem--
		}
		mut byte_off := boff + u64(4) + u64(cur_lane >> 1)
		for rem >= 2 {
			bv := unsafe { w_ptr[byte_off] }
			q0 := f64(i32(bv & 0x0f) - 8)
			acc.add((q0 * sc) * unsafe { x_ptr[cur_c] }) or { return translate_lower_error(err) }
			q1 := f64(i32((bv >> 4) & 0x0f) - 8)
			acc.add((q1 * sc) * unsafe { x_ptr[cur_c + 1] }) or {
				return translate_lower_error(err)
			}
			byte_off++
			cur_c += 2
			rem -= 2
		}
		if rem == 1 {
			bv := unsafe { w_ptr[byte_off] }
			q0 := f64(i32(bv & 0x0f) - 8)
			acc.add((q0 * sc) * unsafe { x_ptr[cur_c] }) or { return translate_lower_error(err) }
		}
		c += chunk
		bidx++
		lane = 0
	}
	return acc.sum() or { return translate_lower_error(err) }
}

fn gemv_q8_row_at_1d(w_ptr &u8, x tensor.TensorView[f64], row_base u64, k i64, blk_size u32, blk_bytes u64, nan_policy kernels.NanPolicy) !f64 {
	mut acc := numeric.new_accumulator(nan_policy) or { return translate_lower_error(err) }
	blk_u64 := u64(blk_size)
	mut bidx := row_base / blk_u64
	mut lane := int(row_base % blk_u64)
	mut c := i64(0)
	for c < k {
		rem_row := k - c
		rem_blk := i64(blk_size) - i64(lane)
		chunk := if rem_row < rem_blk { rem_row } else { rem_blk }
		boff := bidx * blk_bytes
		sc := read_f32_scale_raw(w_ptr, boff)
		pay_off := boff + u64(4) + u64(lane)
		for j := i64(0); j < chunk; j++ {
			q := f64(i8(unsafe { w_ptr[pay_off + u64(j)] }))
			xv := x.at_1d(c + j) or { return translate_lower_error(err) }
			prod := (q * sc) * xv
			if nan_policy == .reject && !math.is_finite(prod) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
			}
			acc.add(prod) or { return translate_lower_error(err) }
		}
		c += chunk
		bidx++
		lane = 0
	}
	row_sum := acc.sum() or { return translate_lower_error(err) }
	if nan_policy == .reject && !math.is_finite(row_sum) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
	}
	return row_sum
}

fn gemv_q4_row_at_1d(w_ptr &u8, x tensor.TensorView[f64], row_base u64, k i64, blk_size u32, blk_bytes u64, nan_policy kernels.NanPolicy) !f64 {
	mut acc := numeric.new_accumulator(nan_policy) or { return translate_lower_error(err) }
	blk_u64 := u64(blk_size)
	mut bidx := row_base / blk_u64
	mut lane := int(row_base % blk_u64)
	mut c := i64(0)
	for c < k {
		rem_row := k - c
		rem_blk := i64(blk_size) - i64(lane)
		chunk := if rem_row < rem_blk { rem_row } else { rem_blk }
		boff := bidx * blk_bytes
		sc := read_f32_scale_raw(w_ptr, boff)
		mut cur_lane := lane
		mut cur_c := c
		mut rem := chunk
		if (cur_lane & 1) == 1 {
			bv := unsafe { w_ptr[boff + u64(4) + u64(cur_lane >> 1)] }
			q := f64(i32((bv >> 4) & 0x0f) - 8)
			xv := x.at_1d(cur_c) or { return translate_lower_error(err) }
			prod := (q * sc) * xv
			if nan_policy == .reject && !math.is_finite(prod) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
			}
			acc.add(prod) or { return translate_lower_error(err) }
			cur_lane++
			cur_c++
			rem--
		}
		mut byte_off := boff + u64(4) + u64(cur_lane >> 1)
		for rem >= 2 {
			bv := unsafe { w_ptr[byte_off] }
			q0 := f64(i32(bv & 0x0f) - 8)
			xv0 := x.at_1d(cur_c) or { return translate_lower_error(err) }
			p0 := (q0 * sc) * xv0
			if nan_policy == .reject && !math.is_finite(p0) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
			}
			acc.add(p0) or { return translate_lower_error(err) }
			q1 := f64(i32((bv >> 4) & 0x0f) - 8)
			xv1 := x.at_1d(cur_c + 1) or { return translate_lower_error(err) }
			p1 := (q1 * sc) * xv1
			if nan_policy == .reject && !math.is_finite(p1) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
			}
			acc.add(p1) or { return translate_lower_error(err) }
			byte_off++
			cur_c += 2
			rem -= 2
		}
		if rem == 1 {
			bv := unsafe { w_ptr[byte_off] }
			q0 := f64(i32(bv & 0x0f) - 8)
			xv0 := x.at_1d(cur_c) or { return translate_lower_error(err) }
			p0 := (q0 * sc) * xv0
			if nan_policy == .reject && !math.is_finite(p0) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product in gemv')
			}
			acc.add(p0) or { return translate_lower_error(err) }
		}
		c += chunk
		bidx++
		lane = 0
	}
	row_sum := acc.sum() or { return translate_lower_error(err) }
	if nan_policy == .reject && !math.is_finite(row_sum) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite row sum in gemv')
	}
	return row_sum
}

// gemv_packed_into_f64 computes out = weights @ x for rank-2 PackedWeights [M, K] and rank-1 x [K].
// Specializes .q8_0_v1 and .q4_0_v1 with in-register dequantization and zero dense matrix
// materialization. Error-atomic: preflights validity, shapes, and x finiteness (under .reject)
// and stages all M row sums in scratch before mutating out.
pub fn gemv_packed_into_f64(mut out tensor.TensorMutView[f64], weights &PackedWeights, x tensor.TensorView[f64], nan_policy kernels.NanPolicy) ! {
	if !weights.is_valid() || !x.is_valid() || !out.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized gemv operand')
	}
	if !out.device().is_cpu() || !x.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU view unsupported in gemv')
	}
	if nan_policy == .unset || weights.fmt == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy or packed format')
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

	mut x_scratch := memory.Buffer[f64]{}
	mut has_x_scratch := false
	defer {
		if has_x_scratch {
			x_scratch.destroy()
		}
	}
	mut x_ptr := unsafe { &f64(nil) }
	mut has_x_ptr := false
	mut max_abs_x := 0.0
	if k > 0 {
		if x.is_c_contiguous() {
			if x_mv := x.as_memory_view() {
				x_ptr = unsafe { &f64(x_mv.raw_ptr()) }
				has_x_ptr = true
				if nan_policy == .reject {
					for c := i64(0); c < k; c++ {
						xv := unsafe { x_ptr[c] }
						if !math.is_finite(xv) {
							return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input in gemv')
						}
						ax := math.abs(xv)
						if ax > max_abs_x {
							max_abs_x = ax
						}
					}
				}
			} else {
				errors.destroy_error(err)
			}
		} else if m > 0 && k <= gemv_x_scratch_max_elems {
			if xb := memory.buffer[f64](int(k)) {
				x_scratch = xb
				has_x_scratch = true
				mut xs_mv := x_scratch.as_mut_view() or { return translate_lower_error(err) }
				xs_ptr := unsafe { &f64(xs_mv.raw_mut_ptr()) }
				for c := i64(0); c < k; c++ {
					xv := x.at_1d(c) or { return translate_lower_error(err) }
					if nan_policy == .reject {
						if !math.is_finite(xv) {
							return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input in gemv')
						}
						ax := math.abs(xv)
						if ax > max_abs_x {
							max_abs_x = ax
						}
					}
					unsafe {
						xs_ptr[c] = xv
					}
				}
				x_ptr = xs_ptr
				has_x_ptr = true
			} else {
				errors.destroy_error(err)
			}
		}
		if !has_x_ptr && nan_policy == .reject {
			for c := i64(0); c < k; c++ {
				xv := x.at_1d(c) or { return translate_lower_error(err) }
				if !math.is_finite(xv) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input in gemv')
				}
			}
		}
	}
	if m == 0 {
		return
	}
	if k == 0 {
		out.fill(0.0) or { return translate_lower_error(err) }
		return
	}
	w_mv := weights.buf.as_view() or { return translate_lower_error(err) }
	w_ptr := unsafe { &u8(w_mv.raw_ptr()) }
	blk_size := weights.blk_size
	blk_bytes := pack_block_byte_size(weights.fmt, blk_size)

	mut scratch := memory.buffer[f64](int(m)) or { return translate_lower_error(err) }
	defer {
		scratch.destroy()
	}
	mut s_mv := scratch.as_mut_view() or { return translate_lower_error(err) }
	s_ptr := unsafe { &f64(s_mv.raw_mut_ptr()) }

	if !has_x_ptr {
		if weights.fmt == .q8_0_v1 {
			for r := i64(0); r < m; r++ {
				row_sum := gemv_q8_row_at_1d(w_ptr, x, u64(r) * u64(k), k, blk_size, blk_bytes,
					nan_policy)!
				unsafe {
					s_ptr[r] = row_sum
				}
			}
		} else {
			for r := i64(0); r < m; r++ {
				row_sum := gemv_q4_row_at_1d(w_ptr, x, u64(r) * u64(k), k, blk_size, blk_bytes,
					nan_policy)!
				unsafe {
					s_ptr[r] = row_sum
				}
			}
		}
	} else if nan_policy == .reject {
		aligned := (k % i64(blk_size)) == 0
		if weights.fmt == .q8_0_v1 {
			mut r := i64(0)
			if aligned {
				blocks_per_row := u64(k) / u64(blk_size)
				for m - r >= 4 {
					gemv_q8_4rows_aligned_reject(w_ptr, x_ptr, s_ptr, max_abs_x, r,
						blocks_per_row, blk_size, blk_bytes)!
					r += 4
				}
			}
			for r < m {
				row_sum := gemv_q8_row_reject(w_ptr, x_ptr, max_abs_x, u64(r) * u64(k),
					k, blk_size, blk_bytes)!
				unsafe {
					s_ptr[r] = row_sum
				}
				r++
			}
		} else {
			mut r := i64(0)
			if aligned {
				blocks_per_row := u64(k) / u64(blk_size)
				for m - r >= 4 {
					gemv_q4_4rows_aligned_reject(w_ptr, x_ptr, s_ptr, max_abs_x, r,
						blocks_per_row, blk_size, blk_bytes)!
					r += 4
				}
			}
			for r < m {
				row_sum := gemv_q4_row_reject(w_ptr, x_ptr, max_abs_x, u64(r) * u64(k),
					k, blk_size, blk_bytes)!
				unsafe {
					s_ptr[r] = row_sum
				}
				r++
			}
		}
	} else {
		if weights.fmt == .q8_0_v1 {
			for r := i64(0); r < m; r++ {
				row_sum := gemv_q8_row_propagate(w_ptr, x_ptr, u64(r) * u64(k), k, blk_size,
					blk_bytes)!
				unsafe {
					s_ptr[r] = row_sum
				}
			}
		} else {
			for r := i64(0); r < m; r++ {
				row_sum := gemv_q4_row_propagate(w_ptr, x_ptr, u64(r) * u64(k), k, blk_size,
					blk_bytes)!
				unsafe {
					s_ptr[r] = row_sum
				}
			}
		}
	}

	if out.is_c_contiguous() {
		if mut o_mv := out.as_memory_mut_view() {
			o_ptr := unsafe { &f64(o_mv.raw_mut_ptr()) }
			for r := i64(0); r < m; r++ {
				unsafe {
					o_ptr[r] = s_ptr[r]
				}
			}
			return
		} else {
			errors.destroy_error(err)
		}
	}
	for r := i64(0); r < m; r++ {
		out.set_1d(r, unsafe { s_ptr[r] }) or { return translate_lower_error(err) }
	}
}
