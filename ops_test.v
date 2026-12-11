module tensor

import base.errors
import math

fn test_ops_sum_and_dot_strided() {
	va := [1.0, 2.0, 3.0, 4.0]
	vb := [4.0, 3.0, 2.0, 1.0]
	defer {
		unsafe {
			va.free()
			vb.free()
		}
	}
	mut ta := from_slice[f64](va, shape_1d(4)!, .row_major)!
	mut tb := from_slice[f64](vb, shape_1d(4)!, .row_major)!
	defer {
		ta.destroy()
		tb.destroy()
	}
	a := ta.as_view()!
	b := tb.as_view()!
	af := a.flip_axis(0)!
	assert sum_f64(a, .strict, .reject)! == 10.0
	assert sum_f64(af, .strict, .reject)! == 10.0
	assert sum_f64(af, .approx, .reject)! == 10.0
	assert dot_f64(a, b, .strict, .reject)! == 20.0
	assert dot_f64(af, b, .strict, .reject)! == 30.0
	assert dot_compensated_f64(af, b, .reject)! == 30.0

	// Compensated sum cancellation
	comp_vals := [1e16, 1.0, -1e16]
	defer {
		unsafe { comp_vals.free() }
	}
	mut tc := from_slice[f64](comp_vals, shape_1d(3)!, .row_major)!
	defer {
		tc.destroy()
	}
	assert sum_compensated_f64(tc.as_view()!, .reject)! == 1.0

	// Unset & NaN rejection
	if _ := sum_f64(a, .unset, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	nan_vals := [1.0, math.nan()]
	defer {
		unsafe { nan_vals.free() }
	}
	mut tn := from_slice[f64](nan_vals, shape_1d(2)!, .row_major)!
	defer {
		tn.destroy()
	}
	if _ := sum_f64(tn.as_view()!, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
}

fn test_ops_sum_i64_policies() {
	vals := [max_i64, i64(1), i64(-2)]
	defer {
		unsafe { vals.free() }
	}
	mut t := from_slice[i64](vals, shape_1d(3)!, .row_major)!
	defer {
		t.destroy()
	}
	v := t.as_view()!
	if _ := sum_i64(v, .checked) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	assert sum_i64(v, .saturating)! == max_i64 - 2
	assert sum_i64(v, .wrapping)! == max_i64 - 1
}

fn test_ops_add_broadcast_overlap_and_scale_atomic() {
	a_vals := [10.0, 20.0]
	b_vals := [1.0, 2.0]
	defer {
		unsafe {
			a_vals.free()
			b_vals.free()
		}
	}
	mut ta := from_slice[f64](a_vals, shape_2d(2, 1)!, .row_major)!
	mut tb := from_slice[f64](b_vals, shape_2d(1, 2)!, .row_major)!
	mut tout := zeros[f64](shape_2d(2, 2)!, .row_major)!
	defer {
		ta.destroy()
		tb.destroy()
		tout.destroy()
	}
	mut omv := tout.as_mut_view()!
	add_into_f64(mut omv, ta.as_view()!, tb.as_view()!, .forbid_overlap, .reject)!
	assert tout.at_2d(0, 0)! == 11.0
	assert tout.at_2d(0, 1)! == 12.0
	assert tout.at_2d(1, 0)! == 21.0
	assert tout.at_2d(1, 1)! == 22.0

	// Overlap denied atomically
	o_vals := [10.0, 20.0, 30.0, 40.0]
	defer {
		unsafe { o_vals.free() }
	}
	mut to := from_slice[f64](o_vals, shape_2d(2, 2)!, .row_major)!
	defer {
		to.destroy()
	}
	mut tomv := to.as_mut_view()!
	if _ := add_into_f64(mut tomv, to.as_view()!, to.as_view()!, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	if _ := add_into_f64(mut tomv, to.transpose_2d()!, to.as_view()!, .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert to.at_2d(0, 0)! == 10.0 && to.at_2d(1, 1)! == 40.0

	// Scale NaN atomic
	s_vals := [1.0, 2.0, 3.0]
	defer {
		unsafe { s_vals.free() }
	}
	mut ts := from_slice[f64](s_vals, shape_1d(3)!, .row_major)!
	defer {
		ts.destroy()
	}
	mut tsmv := ts.as_mut_view()!
	if _ := scale_into_f64(mut tsmv, ts.as_view()!, math.inf(1), .allow_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert ts.at_1d(0)! == 1.0 && ts.at_1d(1)! == 2.0 && ts.at_1d(2)! == 3.0
}

fn test_ops_axpy_fma_bits_and_matmul_atomic() {
	x_vals := [1.0 - math.pow(2.0, -27.0)]
	y_vals := [-1.0]
	defer {
		unsafe {
			x_vals.free()
			y_vals.free()
		}
	}
	alpha := 1.0 + math.pow(2.0, -27.0)
	mut tx := from_slice[f64](x_vals, shape_1d(1)!, .row_major)!
	mut ty_strict := from_slice[f64](y_vals, shape_1d(1)!, .row_major)!
	mut ty_approx := from_slice[f64](y_vals, shape_1d(1)!, .row_major)!
	defer {
		tx.destroy()
		ty_strict.destroy()
		ty_approx.destroy()
	}
	mut ys := ty_strict.as_mut_view()!
	mut ya := ty_approx.as_mut_view()!
	axpy_into_f64(mut ys, alpha, tx.as_view()!, .strict, .forbid_overlap, .reject)!
	axpy_into_f64(mut ya, alpha, tx.as_view()!, .approx, .forbid_overlap, .reject)!
	assert math.f64_bits(ty_strict.at_1d(0)!) == u64(0xbc90000000000000)
	assert math.f64_bits(ty_approx.at_1d(0)!) == u64(0x0000000000000000)

	// Matmul strided
	m_vals := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	defer {
		unsafe { m_vals.free() }
	}
	mut tm := from_slice[f64](m_vals, shape_2d(2, 3)!, .row_major)!
	mut mout := zeros[f64](shape_2d(2, 2)!, .row_major)!
	defer {
		tm.destroy()
		mout.destroy()
	}
	mut momv := mout.as_mut_view()!
	matmul_into_f64(mut momv, tm.as_view()!, tm.transpose_2d()!, .strict, .reject)!
	assert mout.at_2d(0, 0)! == 14.0
	assert mout.at_2d(0, 1)! == 32.0
	assert mout.at_2d(1, 0)! == 32.0
	assert mout.at_2d(1, 1)! == 77.0

	// Matmul late-row overflow error atomicity
	a_ov := [1.0, 1.0, 1e308, 1e308]
	b_ov := [1.0, 1.0, 1.0, 1.0]
	defer {
		unsafe {
			a_ov.free()
			b_ov.free()
		}
	}
	mut tao := from_slice[f64](a_ov, shape_2d(2, 2)!, .row_major)!
	mut tbo := from_slice[f64](b_ov, shape_2d(2, 2)!, .row_major)!
	mut out_ov := full[f64](shape_2d(2, 2)!, 9.0, .row_major)!
	defer {
		tao.destroy()
		tbo.destroy()
		out_ov.destroy()
	}
	mut omv_ov := out_ov.as_mut_view()!
	if _ := matmul_into_f64(mut omv_ov, tao.as_view()!, tbo.as_view()!, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert out_ov.at_2d(0, 0)! == 9.0 && out_ov.at_2d(1, 1)! == 9.0
}
