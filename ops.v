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
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			off := layout_offset_coords(v.layout, chk_coords)
			val := unsafe { v.ptr[off] }
			if !math.is_finite(val) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input under reject policy')
			}
			if !c_order_advance(v.layout.shp, mut chk_coords) {
				break
			}
		}
	}
	mut acc := 0.0
	mut coords := [16]i64{}
	if mode == .strict {
		for {
			off := layout_offset_coords(v.layout, coords)
			acc += unsafe { v.ptr[off] }
			if !c_order_advance(v.layout.shp, mut coords) {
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
			off := layout_offset_coords(v.layout, coords)
			val := unsafe { v.ptr[off] }
			match lane {
				0 { a0 += val }
				1 { a1 += val }
				2 { a2 += val }
				else { a3 += val }
			}
			lane = (lane + 1) & 3
			if !c_order_advance(v.layout.shp, mut coords) {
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
	mut coords := [16]i64{}
	for {
		off := layout_offset_coords(v.layout, coords)
		val := unsafe { v.ptr[off] }
		acc.add(val) or { return translate_kernels_error(err) }
		if !c_order_advance(v.layout.shp, mut coords) {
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
	mut coords := [16]i64{}
	match overflow {
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset overflow policy')
		}
		.checked {
			mut acc := i64(0)
			for {
				off := layout_offset_coords(v.layout, coords)
				val := unsafe { v.ptr[off] }
				if val > 0 && acc > max_i64 - val {
					return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum overflow')
				}
				if val < 0 && acc < min_i64 - val {
					return errors.new_literal(err_overflow, .invalid_input, 'signed i64 sum underflow')
				}
				acc += val
				if !c_order_advance(v.layout.shp, mut coords) {
					break
				}
			}
			return acc
		}
		.saturating {
			mut acc := i64(0)
			for {
				off := layout_offset_coords(v.layout, coords)
				val := unsafe { v.ptr[off] }
				if val > 0 && acc > max_i64 - val {
					acc = max_i64
				} else if val < 0 && acc < min_i64 - val {
					acc = min_i64
				} else {
					acc += val
				}
				if !c_order_advance(v.layout.shp, mut coords) {
					break
				}
			}
			return acc
		}
		.wrapping {
			mut uacc := u64(0)
			for {
				off := layout_offset_coords(v.layout, coords)
				val := unsafe { v.ptr[off] }
				uacc += u64(val)
				if !c_order_advance(v.layout.shp, mut coords) {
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
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			oa := layout_offset_coords(ba.layout, chk_coords)
			ob := layout_offset_coords(bb.layout, chk_coords)
			va := unsafe { ba.ptr[oa] }
			vb := unsafe { bb.ptr[ob] }
			if !math.is_finite(va) || !math.is_finite(vb) || !math.is_finite(va + vb) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
			if !c_order_advance(bshape, mut chk_coords) {
				break
			}
		}
	}
	mut coords := [16]i64{}
	for {
		oa := layout_offset_coords(ba.layout, coords)
		ob := layout_offset_coords(bb.layout, coords)
		oo := layout_offset_coords(out.layout, coords)
		unsafe {
			out.ptr[oo] = ba.ptr[oa] + bb.ptr[ob]
		}
		if !c_order_advance(bshape, mut coords) {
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
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			oa := layout_offset_coords(a.layout, chk_coords)
			va := unsafe { a.ptr[oa] }
			if !math.is_finite(va) || !math.is_finite(va * factor) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value under reject policy')
			}
			if !c_order_advance(a.layout.shp, mut chk_coords) {
				break
			}
		}
	}
	mut coords := [16]i64{}
	for {
		oa := layout_offset_coords(a.layout, coords)
		oo := layout_offset_coords(out.layout, coords)
		unsafe {
			out.ptr[oo] = a.ptr[oa] * factor
		}
		if !c_order_advance(a.layout.shp, mut coords) {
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
	if nan_policy == .reject {
		mut chk_coords := [16]i64{}
		for {
			ox := layout_offset_coords(x.layout, chk_coords)
			oy := layout_offset_coords(y.layout, chk_coords)
			vx := unsafe { x.ptr[ox] }
			vy := unsafe { y.ptr[oy] }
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
			if !c_order_advance(x.layout.shp, mut chk_coords) {
				break
			}
		}
	}
	mut coords := [16]i64{}
	for {
		ox := layout_offset_coords(x.layout, coords)
		oy := layout_offset_coords(y.layout, coords)
		vx := unsafe { x.ptr[ox] }
		vy := unsafe { y.ptr[oy] }
		unsafe {
			y.ptr[oy] = if mode == .strict {
				math.fma(alpha, vx, vy)
			} else {
				mul_f64_unfused(alpha, vx) + vy
			}
		}
		if !c_order_advance(x.layout.shp, mut coords) {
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
