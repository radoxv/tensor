module tensor

import base.errors
import kernels
import kernels.arith
import kernels.numeric
import math
import memory

fn translate_kernels_error(err IError) IError {
	code := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	return match code {
		kernels.err_nan_or_inf, numeric.err_nan_or_inf, arith.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
		}
		kernels.err_invalid_policy, numeric.err_invalid_policy, arith.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid policy')
		}
		kernels.err_overlap_denied, arith.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'overlap denied')
		}
		kernels.err_overflow, numeric.err_overflow, arith.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		kernels.err_length_mismatch, numeric.err_length_mismatch, arith.err_length_mismatch {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'shape mismatch')
		}
		kernels.err_invalid_view, numeric.err_uninitialized, arith.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
		}
		else {
			errors.new_literal(err_invalid_policy, cat, 'kernel error')
		}
	}
}

@[noinline]
fn mul_f64_unfused(a f64, b f64) f64 {
	return a * b
}

struct CollapsedIter1 {
	inner_len  i64
	inner_s0   i64
	off0       i64
	outer_ndim int
	outer_dims [16]i64
	outer_s0   [16]i64
}

struct CollapsedIter2 {
	inner_len  i64
	inner_s0   i64
	inner_s1   i64
	off0       i64
	off1       i64
	outer_ndim int
	outer_dims [16]i64
	outer_s0   [16]i64
	outer_s1   [16]i64
}

struct CollapsedIter3 {
	inner_len  i64
	inner_s0   i64
	inner_s1   i64
	inner_s2   i64
	off0       i64
	off1       i64
	off2       i64
	outer_ndim int
	outer_dims [16]i64
	outer_s0   [16]i64
	outer_s1   [16]i64
	outer_s2   [16]i64
}

@[inline]
fn stride_merge_matches(d_inner i64, s_inner i64, s_outer i64) bool {
	if d_inner < 2 {
		return false
	}
	if s_inner == 0 {
		return s_outer == 0
	}
	if s_inner > 0 {
		return s_inner <= max_i64 / d_inner && d_inner * s_inner == s_outer
	}
	return s_inner >= min_i64 / d_inner && d_inner * s_inner == s_outer
}

fn collapse_layouts_1(l0 TensorLayout) CollapsedIter1 {
	shp := l0.shp
	if shp.is_empty() {
		return CollapsedIter1{
			off0: l0.off
		}
	}
	mut dims := [16]i64{}
	mut s0 := [16]i64{}
	mut k := 0
	for i := 0; i < shp.ndim; i++ {
		d := shp.raw_dim(i)
		if d == 1 {
			continue
		}
		st0 := l0.raw_stride(i)
		if k > 0 && dims[k - 1] <= max_i64 / d && stride_merge_matches(d, st0, s0[k - 1]) {
			dims[k - 1] *= d
			s0[k - 1] = st0
		} else {
			dims[k] = d
			s0[k] = st0
			k++
		}
	}
	if k == 0 {
		return CollapsedIter1{
			inner_len: 1
			off0:      l0.off
		}
	}
	last := k - 1
	return CollapsedIter1{
		inner_len:  dims[last]
		inner_s0:   s0[last]
		off0:       l0.off
		outer_ndim: last
		outer_dims: dims
		outer_s0:   s0
	}
}

fn collapse_layouts_2(l0 TensorLayout, l1 TensorLayout) CollapsedIter2 {
	shp := l0.shp
	if shp.is_empty() {
		return CollapsedIter2{
			off0: l0.off
			off1: l1.off
		}
	}
	mut dims := [16]i64{}
	mut s0 := [16]i64{}
	mut s1 := [16]i64{}
	mut k := 0
	for i := 0; i < shp.ndim; i++ {
		d := shp.raw_dim(i)
		if d == 1 {
			continue
		}
		st0 := l0.raw_stride(i)
		st1 := l1.raw_stride(i)
		if k > 0 && dims[k - 1] <= max_i64 / d && stride_merge_matches(d, st0, s0[k - 1])
			&& stride_merge_matches(d, st1, s1[k - 1]) {
			dims[k - 1] *= d
			s0[k - 1] = st0
			s1[k - 1] = st1
		} else {
			dims[k] = d
			s0[k] = st0
			s1[k] = st1
			k++
		}
	}
	if k == 0 {
		return CollapsedIter2{
			inner_len: 1
			off0:      l0.off
			off1:      l1.off
		}
	}
	last := k - 1
	return CollapsedIter2{
		inner_len:  dims[last]
		inner_s0:   s0[last]
		inner_s1:   s1[last]
		off0:       l0.off
		off1:       l1.off
		outer_ndim: last
		outer_dims: dims
		outer_s0:   s0
		outer_s1:   s1
	}
}

fn collapse_layouts_3(l0 TensorLayout, l1 TensorLayout, l2 TensorLayout) CollapsedIter3 {
	shp := l0.shp
	if shp.is_empty() {
		return CollapsedIter3{
			off0: l0.off
			off1: l1.off
			off2: l2.off
		}
	}
	mut dims := [16]i64{}
	mut s0 := [16]i64{}
	mut s1 := [16]i64{}
	mut s2 := [16]i64{}
	mut k := 0
	for i := 0; i < shp.ndim; i++ {
		d := shp.raw_dim(i)
		if d == 1 {
			continue
		}
		st0 := l0.raw_stride(i)
		st1 := l1.raw_stride(i)
		st2 := l2.raw_stride(i)
		if k > 0 && dims[k - 1] <= max_i64 / d && stride_merge_matches(d, st0, s0[k - 1])
			&& stride_merge_matches(d, st1, s1[k - 1]) && stride_merge_matches(d, st2, s2[k - 1]) {
			dims[k - 1] *= d
			s0[k - 1] = st0
			s1[k - 1] = st1
			s2[k - 1] = st2
		} else {
			dims[k] = d
			s0[k] = st0
			s1[k] = st1
			s2[k] = st2
			k++
		}
	}
	if k == 0 {
		return CollapsedIter3{
			inner_len: 1
			off0:      l0.off
			off1:      l1.off
			off2:      l2.off
		}
	}
	last := k - 1
	return CollapsedIter3{
		inner_len:  dims[last]
		inner_s0:   s0[last]
		inner_s1:   s1[last]
		inner_s2:   s2[last]
		off0:       l0.off
		off1:       l1.off
		off2:       l2.off
		outer_ndim: last
		outer_dims: dims
		outer_s0:   s0
		outer_s1:   s1
		outer_s2:   s2
	}
}

@[inline]
fn advance_outer(outer_ndim int, dims [16]i64, mut coords [16]i64) bool {
	for i := outer_ndim - 1; i >= 0; i-- {
		coords[i]++
		if coords[i] < dims[i] {
			return true
		}
		coords[i] = 0
	}
	return false
}

@[inline]
fn outer_offset(base i64, outer_ndim int, strides [16]i64, coords [16]i64) i64 {
	mut acc := base
	for i := 0; i < outer_ndim; i++ {
		acc += coords[i] * strides[i]
	}
	return acc
}

fn check_view_finite_f64(v TensorView[f64]) ! {
	if v.is_empty() {
		return
	}
	it := collapse_layouts_1(v.layout)
	n := it.inner_len
	s0 := it.inner_s0
	mut coords := [16]i64{}
	for {
		o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
		if s0 == 0 {
			if !math.is_finite(unsafe { v.ptr[o0] }) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		} else if s0 == 1 {
			p := unsafe { v.ptr + o0 }
			for j := i64(0); j < n; j++ {
				if !math.is_finite(unsafe { p[j] }) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
			}
		} else if s0 == -1 {
			for j := i64(0); j < n; j++ {
				if !math.is_finite(unsafe { v.ptr[o0 - j] }) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
			}
		} else {
			for j := i64(0); j < n; j++ {
				if !math.is_finite(unsafe { v.ptr[o0 + j * s0] }) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
			}
		}
		if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
			break
		}
	}
}

// sum_f64 reduces all logical elements of v under explicit FpMode and NanPolicy.
// Delegates C-contiguous views directly to kernels.sum_view_f64.
pub fn sum_f64(v TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) !f64 {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy')
	}
	if v.is_empty() {
		return 0.0
	}
	if v.is_c_contiguous() {
		mv := v.as_memory_view()!
		return kernels.sum_view_f64(mv, mode, nan_policy) or {
			return translate_kernels_error(err)
		}
	}
	it := collapse_layouts_1(v.layout)
	n := it.inner_len
	s0 := it.inner_s0
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, chk_coords)
			if s0 == 0 {
				if !math.is_finite(unsafe { v.ptr[o0] }) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
			} else if s0 == 1 {
				p := unsafe { v.ptr + o0 }
				for j := i64(0); j < n; j++ {
					if !math.is_finite(unsafe { p[j] }) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
					}
				}
			} else if s0 == -1 {
				for j := i64(0); j < n; j++ {
					if !math.is_finite(unsafe { v.ptr[o0 - j] }) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
					}
				}
			} else {
				for j := i64(0); j < n; j++ {
					if !math.is_finite(unsafe { v.ptr[o0 + j * s0] }) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
					}
				}
			}
			if !advance_outer(it.outer_ndim, it.outer_dims, mut chk_coords) {
				break
			}
		}
	}
	mut acc := 0.0
	mut coords := [16]i64{}
	if mode == .strict {
		for {
			o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
			if s0 == 1 {
				p := unsafe { v.ptr + o0 }
				for j := i64(0); j < n; j++ {
					acc += unsafe { p[j] }
				}
			} else if s0 == -1 {
				for j := i64(0); j < n; j++ {
					acc += unsafe { v.ptr[o0 - j] }
				}
			} else if s0 == 0 {
				val := unsafe { v.ptr[o0] }
				for j := i64(0); j < n; j++ {
					acc += val
				}
			} else {
				for j := i64(0); j < n; j++ {
					acc += unsafe { v.ptr[o0 + j * s0] }
				}
			}
			if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
				break
			}
		}
	} else {
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut lane := 0
		for {
			o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
			if s0 == 1 {
				p := unsafe { v.ptr + o0 }
				mut j := i64(0)
				for j < n && lane != 0 {
					val := unsafe { p[j] }
					match lane {
						1 { a1 += val }
						2 { a2 += val }
						else { a3 += val }
					}
					lane = (lane + 1) & 3
					j++
				}
				for n - j >= 4 {
					a0 += unsafe { p[j] }
					a1 += unsafe { p[j + 1] }
					a2 += unsafe { p[j + 2] }
					a3 += unsafe { p[j + 3] }
					j += 4
				}
				for j < n {
					val := unsafe { p[j] }
					match lane {
						0 { a0 += val }
						1 { a1 += val }
						2 { a2 += val }
						else { a3 += val }
					}
					lane = (lane + 1) & 3
					j++
				}
			} else if s0 == -1 {
				mut j := i64(0)
				for j < n && lane != 0 {
					val := unsafe { v.ptr[o0 - j] }
					match lane {
						1 { a1 += val }
						2 { a2 += val }
						else { a3 += val }
					}
					lane = (lane + 1) & 3
					j++
				}
				for n - j >= 4 {
					a0 += unsafe { v.ptr[o0 - j] }
					a1 += unsafe { v.ptr[o0 - (j + 1)] }
					a2 += unsafe { v.ptr[o0 - (j + 2)] }
					a3 += unsafe { v.ptr[o0 - (j + 3)] }
					j += 4
				}
				for j < n {
					val := unsafe { v.ptr[o0 - j] }
					match lane {
						0 { a0 += val }
						1 { a1 += val }
						2 { a2 += val }
						else { a3 += val }
					}
					lane = (lane + 1) & 3
					j++
				}
			} else if s0 == 0 {
				val := unsafe { v.ptr[o0] }
				mut j := i64(0)
				for j < n && lane != 0 {
					match lane {
						1 { a1 += val }
						2 { a2 += val }
						else { a3 += val }
					}
					lane = (lane + 1) & 3
					j++
				}
				for n - j >= 4 {
					a0 += val
					a1 += val
					a2 += val
					a3 += val
					j += 4
				}
				for j < n {
					match lane {
						0 { a0 += val }
						1 { a1 += val }
						2 { a2 += val }
						else { a3 += val }
					}
					lane = (lane + 1) & 3
					j++
				}
			} else {
				for j := i64(0); j < n; j++ {
					val := unsafe { v.ptr[o0 + j * s0] }
					match lane {
						0 { a0 += val }
						1 { a1 += val }
						2 { a2 += val }
						else { a3 += val }
					}
					lane = (lane + 1) & 3
				}
			}
			if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
				break
			}
		}
		acc = (a0 + a1) + (a2 + a3)
	}
	if nan_policy == .reject && !math.is_finite(acc) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite sum under reject policy')
	}
	return acc
}

// sum_compensated_f64 computes a Neumaier compensated sum over v via kernels.numeric.Accumulator.
pub fn sum_compensated_f64(v TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	mut acc := numeric.new_accumulator(nan_policy) or { return translate_kernels_error(err) }
	if v.is_empty() {
		return acc.sum() or { return translate_kernels_error(err) }
	}
	it := collapse_layouts_1(v.layout)
	n := it.inner_len
	s0 := it.inner_s0
	mut coords := [16]i64{}
	for {
		o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
		if s0 == 1 {
			p := unsafe { v.ptr + o0 }
			for j := i64(0); j < n; j++ {
				acc.add(unsafe { p[j] }) or { return translate_kernels_error(err) }
			}
		} else if s0 == -1 {
			for j := i64(0); j < n; j++ {
				acc.add(unsafe { v.ptr[o0 - j] }) or { return translate_kernels_error(err) }
			}
		} else if s0 == 0 {
			val := unsafe { v.ptr[o0] }
			for j := i64(0); j < n; j++ {
				acc.add(val) or { return translate_kernels_error(err) }
			}
		} else {
			for j := i64(0); j < n; j++ {
				acc.add(unsafe { v.ptr[o0 + j * s0] }) or { return translate_kernels_error(err) }
			}
		}
		if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
			break
		}
	}
	return acc.sum() or { return translate_kernels_error(err) }
}

// sum_i64 reduces all logical elements of v under explicit kernels.OverflowPolicy.
pub fn sum_i64(v TensorView[i64], overflow kernels.OverflowPolicy) !i64 {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if overflow == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
	}
	if v.is_empty() {
		return 0
	}
	it := collapse_layouts_1(v.layout)
	n := it.inner_len
	s0 := it.inner_s0
	mut coords := [16]i64{}
	match overflow {
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
		}
		.checked {
			mut acc := i64(0)
			for {
				o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
				if s0 == 1 {
					p := unsafe { v.ptr + o0 }
					for j := i64(0); j < n; j++ {
						val := unsafe { p[j] }
						if val > 0 && acc > max_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum overflow')
						}
						if val < 0 && acc < min_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum underflow')
						}
						acc += val
					}
				} else if s0 == -1 {
					for j := i64(0); j < n; j++ {
						val := unsafe { v.ptr[o0 - j] }
						if val > 0 && acc > max_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum overflow')
						}
						if val < 0 && acc < min_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum underflow')
						}
						acc += val
					}
				} else if s0 == 0 {
					val := unsafe { v.ptr[o0] }
					for j := i64(0); j < n; j++ {
						if val > 0 && acc > max_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum overflow')
						}
						if val < 0 && acc < min_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum underflow')
						}
						acc += val
					}
				} else {
					for j := i64(0); j < n; j++ {
						val := unsafe { v.ptr[o0 + j * s0] }
						if val > 0 && acc > max_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum overflow')
						}
						if val < 0 && acc < min_i64 - val {
							return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum underflow')
						}
						acc += val
					}
				}
				if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
					break
				}
			}
			return acc
		}
		.saturating {
			mut acc := i64(0)
			for {
				o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
				if s0 == 1 {
					p := unsafe { v.ptr + o0 }
					for j := i64(0); j < n; j++ {
						val := unsafe { p[j] }
						if val > 0 && acc > max_i64 - val {
							acc = max_i64
						} else if val < 0 && acc < min_i64 - val {
							acc = min_i64
						} else {
							acc += val
						}
					}
				} else if s0 == -1 {
					for j := i64(0); j < n; j++ {
						val := unsafe { v.ptr[o0 - j] }
						if val > 0 && acc > max_i64 - val {
							acc = max_i64
						} else if val < 0 && acc < min_i64 - val {
							acc = min_i64
						} else {
							acc += val
						}
					}
				} else if s0 == 0 {
					val := unsafe { v.ptr[o0] }
					for j := i64(0); j < n; j++ {
						if val > 0 && acc > max_i64 - val {
							acc = max_i64
						} else if val < 0 && acc < min_i64 - val {
							acc = min_i64
						} else {
							acc += val
						}
					}
				} else {
					for j := i64(0); j < n; j++ {
						val := unsafe { v.ptr[o0 + j * s0] }
						if val > 0 && acc > max_i64 - val {
							acc = max_i64
						} else if val < 0 && acc < min_i64 - val {
							acc = min_i64
						} else {
							acc += val
						}
					}
				}
				if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
					break
				}
			}
			return acc
		}
		.wrapping {
			mut uacc := u64(0)
			for {
				o0 := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
				if s0 == 1 {
					p := unsafe { v.ptr + o0 }
					for j := i64(0); j < n; j++ {
						uacc += u64(unsafe { p[j] })
					}
				} else if s0 == -1 {
					for j := i64(0); j < n; j++ {
						uacc += u64(unsafe { v.ptr[o0 - j] })
					}
				} else if s0 == 0 {
					val := u64(unsafe { v.ptr[o0] })
					uacc += val * u64(n)
				} else {
					for j := i64(0); j < n; j++ {
						uacc += u64(unsafe { v.ptr[o0 + j * s0] })
					}
				}
				if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
					break
				}
			}
			return i64(uacc)
		}
	}
}

// dot_f64 computes the inner product of two equal-length 1D views under explicit FpMode and NanPolicy.
// Delegates C-contiguous views directly to kernels.dot_view_f64.
pub fn dot_f64(a TensorView[f64], b TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) !f64 {
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !a.dev.is_cpu() || !b.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy')
	}
	if a.rank() != 1 || b.rank() != 1 || !a.shape().equals(b.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dot_f64 requires equal-length 1D views')
	}
	if a.is_empty() {
		return 0.0
	}
	if a.is_c_contiguous() && b.is_c_contiguous() {
		return kernels.dot_view_f64(a.as_memory_view()!, b.as_memory_view()!, mode, nan_policy) or {
			return translate_kernels_error(err)
		}
	}
	n := a.layout.shp.d0
	sa := a.layout.s0
	sb := b.layout.s0
	oa := a.layout.off
	ob := b.layout.off
	if nan_policy == .reject {
		for i := i64(0); i < n; i++ {
			va := unsafe { a.ptr[oa + i * sa] }
			vb := unsafe { b.ptr[ob + i * sb] }
			if !math.is_finite(va) || !math.is_finite(vb) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	mut acc := 0.0
	if mode == .strict {
		for i := i64(0); i < n; i++ {
			va := unsafe { a.ptr[oa + i * sa] }
			vb := unsafe { b.ptr[ob + i * sb] }
			acc = math.fma(va, vb, acc)
		}
	} else {
		mut a0 := 0.0
		mut a1 := 0.0
		mut a2 := 0.0
		mut a3 := 0.0
		mut i := i64(0)
		for n - i >= 4 {
			a0 += unsafe { a.ptr[oa + i * sa] * b.ptr[ob + i * sb] }
			a1 += unsafe { a.ptr[oa + (i + 1) * sa] * b.ptr[ob + (i + 1) * sb] }
			a2 += unsafe { a.ptr[oa + (i + 2) * sa] * b.ptr[ob + (i + 2) * sb] }
			a3 += unsafe { a.ptr[oa + (i + 3) * sa] * b.ptr[ob + (i + 3) * sb] }
			i += 4
		}
		mut tail := 0.0
		for i < n {
			tail += unsafe { a.ptr[oa + i * sa] * b.ptr[ob + i * sb] }
			i++
		}
		acc = ((a0 + a1) + (a2 + a3)) + tail
	}
	if nan_policy == .reject && !math.is_finite(acc) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dot product under reject policy')
	}
	return acc
}

// dot_compensated_f64 computes an Ogita-Rump-Oishi Dot2 inner product of two equal-length 1D views.
pub fn dot_compensated_f64(a TensorView[f64], b TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	if !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !a.dev.is_cpu() || !b.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset nan_policy')
	}
	if a.rank() != 1 || b.rank() != 1 || !a.shape().equals(b.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'dot_compensated_f64 requires equal-length 1D views')
	}
	if a.is_empty() {
		return 0.0
	}
	n := a.layout.shp.d0
	sa := a.layout.s0
	sb := b.layout.s0
	oa := a.layout.off
	ob := b.layout.off
	if nan_policy == .reject {
		for i := i64(0); i < n; i++ {
			va := unsafe { a.ptr[oa + i * sa] }
			vb := unsafe { b.ptr[ob + i * sb] }
			if !math.is_finite(va) || !math.is_finite(vb) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
		}
	}
	mut s := 0.0
	mut c := 0.0
	for i := i64(0); i < n; i++ {
		va := unsafe { a.ptr[oa + i * sa] }
		vb := unsafe { b.ptr[ob + i * sb] }
		p := va * vb
		if !math.is_finite(p) || !math.is_finite(s) {
			t := s + p
			if math.is_finite(t) {
				if math.abs(s) >= math.abs(p) {
					c += (s - t) + p
				} else {
					c += (p - t) + s
				}
			} else {
				c = 0.0
			}
			s = t
			continue
		}
		e := math.fma(va, vb, -p)
		t := s + p
		if !math.is_finite(t) {
			s = t
			c = 0.0
			continue
		}
		v := t - s
		q := (s - (t - v)) + (p - v)
		s = t
		c += q + e
	}
	res := if math.is_finite(s) { s + c } else { s }
	if nan_policy == .reject && !math.is_finite(res) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dot product under reject policy')
	}
	return res
}

// add_into_f64 computes out = broadcast(a) + broadcast(b) with explicit AliasPolicy, NanPolicy, and error atomicity.
pub fn add_into_f64(mut out TensorMutView[f64], a TensorView[f64], b TensorView[f64], alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	if !out.is_valid() || !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !out.dev.is_cpu() || !a.dev.is_cpu() || !b.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias_policy or nan_policy')
	}
	bshape := a.shape().broadcast(b.shape())!
	if !bshape.equals(out.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'output shape does not match broadcast shape')
	}
	ba := a.broadcast_to(bshape)!
	bb := b.broadcast_to(bshape)!
	check_tensor_overlap(out, ba, alias_policy)!
	check_tensor_overlap(out, bb, alias_policy)!
	if bshape.is_empty() {
		if nan_policy == .reject {
			check_view_finite_f64(a)!
			check_view_finite_f64(b)!
		}
		return
	}
	if alias_policy == .forbid_overlap && out.is_c_contiguous() && ba.is_c_contiguous()
		&& bb.is_c_contiguous() {
		mut omv := out.as_memory_mut_view()!
		amv := ba.as_memory_view()!
		bmv := bb.as_memory_view()!
		kernels.add_view_into_f64(mut omv, amv, bmv, nan_policy) or {
			return translate_kernels_error(err)
		}
		return
	}
	it := collapse_layouts_3(out.layout, ba.layout, bb.layout)
	n := it.inner_len
	so := it.inner_s0
	sa := it.inner_s1
	sb := it.inner_s2
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			oa := outer_offset(it.off1, it.outer_ndim, it.outer_s1, chk_coords)
			ob := outer_offset(it.off2, it.outer_ndim, it.outer_s2, chk_coords)
			if sa == 1 && sb == 1 {
				pa := unsafe { ba.ptr + oa }
				pb := unsafe { bb.ptr + ob }
				for j := i64(0); j < n; j++ {
					va := unsafe { pa[j] }
					vb := unsafe { pb[j] }
					if !math.is_finite(va) || !math.is_finite(vb) || !math.is_finite(va + vb) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
					}
				}
			} else if sa == 1 && sb == 0 {
				pa := unsafe { ba.ptr + oa }
				vb := unsafe { bb.ptr[ob] }
				if !math.is_finite(vb) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
				}
				for j := i64(0); j < n; j++ {
					va := unsafe { pa[j] }
					if !math.is_finite(va) || !math.is_finite(va + vb) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
					}
				}
			} else if sa == 0 && sb == 1 {
				va := unsafe { ba.ptr[oa] }
				pb := unsafe { bb.ptr + ob }
				if !math.is_finite(va) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
				}
				for j := i64(0); j < n; j++ {
					vb := unsafe { pb[j] }
					if !math.is_finite(vb) || !math.is_finite(va + vb) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
					}
				}
			} else if sa == 0 && sb == 0 {
				va := unsafe { ba.ptr[oa] }
				vb := unsafe { bb.ptr[ob] }
				if !math.is_finite(va) || !math.is_finite(vb) || !math.is_finite(va + vb) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
				}
			} else {
				for j := i64(0); j < n; j++ {
					va := unsafe { ba.ptr[oa + j * sa] }
					vb := unsafe { bb.ptr[ob + j * sb] }
					if !math.is_finite(va) || !math.is_finite(vb) || !math.is_finite(va + vb) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
					}
				}
			}
			if !advance_outer(it.outer_ndim, it.outer_dims, mut chk_coords) {
				break
			}
		}
	}
	mut coords := [16]i64{}
	for {
		oo := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
		oa := outer_offset(it.off1, it.outer_ndim, it.outer_s1, coords)
		ob := outer_offset(it.off2, it.outer_ndim, it.outer_s2, coords)
		if so == 1 && sa == 1 && sb == 1 {
			po := unsafe { out.ptr + oo }
			pa := unsafe { ba.ptr + oa }
			pb := unsafe { bb.ptr + ob }
			for j := i64(0); j < n; j++ {
				unsafe {
					po[j] = pa[j] + pb[j]
				}
			}
		} else if so == 1 && sa == 1 && sb == 0 {
			po := unsafe { out.ptr + oo }
			pa := unsafe { ba.ptr + oa }
			vb := unsafe { bb.ptr[ob] }
			for j := i64(0); j < n; j++ {
				unsafe {
					po[j] = pa[j] + vb
				}
			}
		} else if so == 1 && sa == 0 && sb == 1 {
			po := unsafe { out.ptr + oo }
			va := unsafe { ba.ptr[oa] }
			pb := unsafe { bb.ptr + ob }
			for j := i64(0); j < n; j++ {
				unsafe {
					po[j] = va + pb[j]
				}
			}
		} else if so == 1 && sa == 0 && sb == 0 {
			po := unsafe { out.ptr + oo }
			sum_val := unsafe { ba.ptr[oa] + bb.ptr[ob] }
			for j := i64(0); j < n; j++ {
				unsafe {
					po[j] = sum_val
				}
			}
		} else {
			for j := i64(0); j < n; j++ {
				unsafe {
					out.ptr[oo + j * so] = ba.ptr[oa + j * sa] + bb.ptr[ob + j * sb]
				}
			}
		}
		if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
			break
		}
	}
}

// scale_into_f64 computes out = a * factor with explicit AliasPolicy, NanPolicy, and error atomicity.
pub fn scale_into_f64(mut out TensorMutView[f64], a TensorView[f64], factor f64, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	if !out.is_valid() || !a.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !out.dev.is_cpu() || !a.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias_policy or nan_policy')
	}
	if !out.shape().equals(a.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'scale_into_f64 shape mismatch')
	}
	check_tensor_overlap(out, a, alias_policy)!
	if nan_policy == .reject && !math.is_finite(factor) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite factor under reject policy')
	}
	if out.is_empty() {
		return
	}
	if out.is_c_contiguous() && a.is_c_contiguous() && out.ptr == a.ptr
		&& out.layout.off == a.layout.off {
		mut omv := out.as_memory_mut_view()!
		kernels.scale_in_place_view_f64(mut omv, factor, nan_policy) or {
			return translate_kernels_error(err)
		}
		return
	}
	it := collapse_layouts_2(out.layout, a.layout)
	n := it.inner_len
	so := it.inner_s0
	sa := it.inner_s1
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			oa := outer_offset(it.off1, it.outer_ndim, it.outer_s1, chk_coords)
			if sa == 1 {
				pa := unsafe { a.ptr + oa }
				for j := i64(0); j < n; j++ {
					va := unsafe { pa[j] }
					if !math.is_finite(va) || !math.is_finite(va * factor) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
					}
				}
			} else if sa == -1 {
				for j := i64(0); j < n; j++ {
					va := unsafe { a.ptr[oa - j] }
					if !math.is_finite(va) || !math.is_finite(va * factor) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
					}
				}
			} else if sa == 0 {
				va := unsafe { a.ptr[oa] }
				if !math.is_finite(va) || !math.is_finite(va * factor) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
				}
			} else {
				for j := i64(0); j < n; j++ {
					va := unsafe { a.ptr[oa + j * sa] }
					if !math.is_finite(va) || !math.is_finite(va * factor) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
					}
				}
			}
			if !advance_outer(it.outer_ndim, it.outer_dims, mut chk_coords) {
				break
			}
		}
	}
	mut coords := [16]i64{}
	for {
		oo := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
		oa := outer_offset(it.off1, it.outer_ndim, it.outer_s1, coords)
		if so == 1 && sa == 1 {
			po := unsafe { out.ptr + oo }
			pa := unsafe { a.ptr + oa }
			for j := i64(0); j < n; j++ {
				unsafe {
					po[j] = pa[j] * factor
				}
			}
		} else if so == 1 && sa == 0 {
			po := unsafe { out.ptr + oo }
			prod := unsafe { a.ptr[oa] * factor }
			for j := i64(0); j < n; j++ {
				unsafe {
					po[j] = prod
				}
			}
		} else if so == -1 && sa == -1 {
			for j := i64(0); j < n; j++ {
				unsafe {
					out.ptr[oo - j] = a.ptr[oa - j] * factor
				}
			}
		} else {
			for j := i64(0); j < n; j++ {
				unsafe {
					out.ptr[oo + j * so] = a.ptr[oa + j * sa] * factor
				}
			}
		}
		if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
			break
		}
	}
}

// axpy_into_f64 computes y = alpha * x + y with explicit FpMode, AliasPolicy, NanPolicy, and error atomicity.
pub fn axpy_into_f64(mut y TensorMutView[f64], alpha f64, x TensorView[f64], mode kernels.FpMode, alias_policy memory.AliasPolicy, nan_policy kernels.NanPolicy) ! {
	if !y.is_valid() || !x.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !y.dev.is_cpu() || !x.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if mode == .unset || alias_policy == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset policy')
	}
	if !y.shape().equals(x.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'axpy_into_f64 shape mismatch')
	}
	check_tensor_overlap(y, x, alias_policy)!
	if nan_policy == .reject && !math.is_finite(alpha) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite alpha under reject policy')
	}
	if y.is_empty() {
		return
	}
	it := collapse_layouts_2(y.layout, x.layout)
	n := it.inner_len
	sy := it.inner_s0
	sx := it.inner_s1
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			oy := outer_offset(it.off0, it.outer_ndim, it.outer_s0, chk_coords)
			ox := outer_offset(it.off1, it.outer_ndim, it.outer_s1, chk_coords)
			if sy == 1 && sx == 1 {
				py := unsafe { y.ptr + oy }
				px := unsafe { x.ptr + ox }
				if mode == .strict {
					for j := i64(0); j < n; j++ {
						vx := unsafe { px[j] }
						vy := unsafe { py[j] }
						if !math.is_finite(vx) || !math.is_finite(vy)
							|| !math.is_finite(math.fma(alpha, vx, vy)) {
							return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
						}
					}
				} else {
					for j := i64(0); j < n; j++ {
						vx := unsafe { px[j] }
						vy := unsafe { py[j] }
						if !math.is_finite(vx) || !math.is_finite(vy)
							|| !math.is_finite(mul_f64_unfused(alpha, vx) + vy) {
							return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
						}
					}
				}
			} else if sy == 1 && sx == 0 {
				py := unsafe { y.ptr + oy }
				vx := unsafe { x.ptr[ox] }
				if !math.is_finite(vx) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
				if mode == .strict {
					for j := i64(0); j < n; j++ {
						vy := unsafe { py[j] }
						if !math.is_finite(vy) || !math.is_finite(math.fma(alpha, vx, vy)) {
							return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
						}
					}
				} else {
					prod := mul_f64_unfused(alpha, vx)
					if !math.is_finite(prod) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite result under reject policy')
					}
					for j := i64(0); j < n; j++ {
						vy := unsafe { py[j] }
						if !math.is_finite(vy) || !math.is_finite(prod + vy) {
							return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
						}
					}
				}
			} else {
				for j := i64(0); j < n; j++ {
					vx := unsafe { x.ptr[ox + j * sx] }
					vy := unsafe { y.ptr[oy + j * sy] }
					if !math.is_finite(vx) || !math.is_finite(vy) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
					}
					val := if mode == .strict {
						math.fma(alpha, vx, vy)
					} else {
						mul_f64_unfused(alpha, vx) + vy
					}
					if !math.is_finite(val) {
						return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite result under reject policy')
					}
				}
			}
			if !advance_outer(it.outer_ndim, it.outer_dims, mut chk_coords) {
				break
			}
		}
	}
	mut coords := [16]i64{}
	for {
		oy := outer_offset(it.off0, it.outer_ndim, it.outer_s0, coords)
		ox := outer_offset(it.off1, it.outer_ndim, it.outer_s1, coords)
		if sy == 1 && sx == 1 {
			py := unsafe { y.ptr + oy }
			px := unsafe { x.ptr + ox }
			if mode == .strict {
				for j := i64(0); j < n; j++ {
					unsafe {
						py[j] = math.fma(alpha, px[j], py[j])
					}
				}
			} else {
				for j := i64(0); j < n; j++ {
					unsafe {
						py[j] = mul_f64_unfused(alpha, px[j]) + py[j]
					}
				}
			}
		} else if sy == 1 && sx == 0 {
			py := unsafe { y.ptr + oy }
			vx := unsafe { x.ptr[ox] }
			if mode == .strict {
				for j := i64(0); j < n; j++ {
					unsafe {
						py[j] = math.fma(alpha, vx, py[j])
					}
				}
			} else {
				prod := mul_f64_unfused(alpha, vx)
				for j := i64(0); j < n; j++ {
					unsafe {
						py[j] = prod + py[j]
					}
				}
			}
		} else {
			if mode == .strict {
				for j := i64(0); j < n; j++ {
					vx := unsafe { x.ptr[ox + j * sx] }
					vy := unsafe { y.ptr[oy + j * sy] }
					unsafe {
						y.ptr[oy + j * sy] = math.fma(alpha, vx, vy)
					}
				}
			} else {
				for j := i64(0); j < n; j++ {
					vx := unsafe { x.ptr[ox + j * sx] }
					vy := unsafe { y.ptr[oy + j * sy] }
					unsafe {
						y.ptr[oy + j * sy] = mul_f64_unfused(alpha, vx) + vy
					}
				}
			}
		}
		if !advance_outer(it.outer_ndim, it.outer_dims, mut coords) {
			break
		}
	}
}

// matmul_into_f64 computes rank-2 matrix product out = a @ b with strict disjointness and error atomicity.
pub fn matmul_into_f64(mut out TensorMutView[f64], a TensorView[f64], b TensorView[f64], mode kernels.FpMode, nan_policy kernels.NanPolicy) ! {
	if !out.is_valid() || !a.is_valid() || !b.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !out.dev.is_cpu() || !a.dev.is_cpu() || !b.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view unsupported')
	}
	if mode == .unset || nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset fp_mode or nan_policy')
	}
	if a.rank() != 2 || b.rank() != 2 || out.rank() != 2 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'matmul_into_f64 requires rank-2 views')
	}
	m := a.layout.shp.d0
	k := a.layout.shp.d1
	bk := b.layout.shp.d0
	n := b.layout.shp.d1
	om := out.layout.shp.d0
	on := out.layout.shp.d1
	if k != bk || om != m || on != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'matmul_into_f64 shape mismatch')
	}
	check_tensor_overlap(out, a, .forbid_overlap)!
	check_tensor_overlap(out, b, .forbid_overlap)!
	if m == 0 || n == 0 {
		if nan_policy == .reject {
			check_view_finite_f64(a)!
			check_view_finite_f64(b)!
		}
		return
	}
	if k == 0 {
		out.fill(0.0)!
		return
	}
	ao := a.layout.off
	as0 := a.layout.s0
	as1 := a.layout.s1
	bo := b.layout.off
	bs0 := b.layout.s0
	bs1 := b.layout.s1
	oo := out.layout.off
	os0 := out.layout.s0
	os1 := out.layout.s1
	if nan_policy == .reject {
		for i := i64(0); i < m; i++ {
			for p := i64(0); p < k; p++ {
				if !math.is_finite(unsafe { a.ptr[ao + i * as0 + p * as1] }) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
			}
		}
		for p := i64(0); p < k; p++ {
			for j := i64(0); j < n; j++ {
				if !math.is_finite(unsafe { b.ptr[bo + p * bs0 + j * bs1] }) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
				}
			}
		}
		for i := i64(0); i < m; i++ {
			for j := i64(0); j < n; j++ {
				mut acc := 0.0
				for p := i64(0); p < k; p++ {
					va := unsafe { a.ptr[ao + i * as0 + p * as1] }
					vb := unsafe { b.ptr[bo + p * bs0 + j * bs1] }
					if mode == .strict {
						acc = math.fma(va, vb, acc)
					} else {
						acc += mul_f64_unfused(va, vb)
					}
				}
				if !math.is_finite(acc) {
					return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite matmul output under reject policy')
				}
			}
		}
	}
	for i := i64(0); i < m; i++ {
		for j := i64(0); j < n; j++ {
			mut acc := 0.0
			for p := i64(0); p < k; p++ {
				va := unsafe { a.ptr[ao + i * as0 + p * as1] }
				vb := unsafe { b.ptr[bo + p * bs0 + j * bs1] }
				if mode == .strict {
					acc = math.fma(va, vb, acc)
				} else {
					acc += mul_f64_unfused(va, vb)
				}
			}
			unsafe {
				out.ptr[oo + i * os0 + j * os1] = acc
			}
		}
	}
}
