module tensor

import base.errors
import kernels
import kernels.numeric
import kernels.random
import math
import memory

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

// Independent uncollapsed N-D coordinate loop oracles for AD-16 differential testing.
fn oracle_sum_f64_nd(v TensorView[f64], mode kernels.FpMode) f64 {
	if v.is_empty() {
		return 0.0
	}
	mut coords := [16]i64{}
	if mode == .strict {
		mut acc := 0.0
		for {
			off := layout_offset_coords(v.layout, coords)
			acc += unsafe { v.ptr[off] }
			if !c_order_advance(v.layout.shp, mut coords) {
				break
			}
		}
		return acc
	}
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
	return (a0 + a1) + (a2 + a3)
}

fn oracle_sum_comp_nd(v TensorView[f64], nan_policy kernels.NanPolicy) !f64 {
	mut acc := numeric.new_accumulator(nan_policy) or { return translate_kernels_error(err) }
	if v.is_empty() {
		return acc.sum() or { return translate_kernels_error(err) }
	}
	mut coords := [16]i64{}
	for {
		off := layout_offset_coords(v.layout, coords)
		acc.add(unsafe { v.ptr[off] }) or { return translate_kernels_error(err) }
		if !c_order_advance(v.layout.shp, mut coords) {
			break
		}
	}
	return acc.sum() or { return translate_kernels_error(err) }
}

fn oracle_sum_i64_nd(v TensorView[i64], overflow kernels.OverflowPolicy) !i64 {
	if v.is_empty() {
		return 0
	}
	mut coords := [16]i64{}
	match overflow {
		.checked {
			mut acc := i64(0)
			for {
				val := unsafe { v.ptr[layout_offset_coords(v.layout, coords)] }
				if val > 0 && acc > max_i64 - val {
					return errors.new_literal(err_overflow, .invalid_input, 'overflow')
				}
				if val < 0 && acc < min_i64 - val {
					return errors.new_literal(err_overflow, .invalid_input, 'underflow')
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
				val := unsafe { v.ptr[layout_offset_coords(v.layout, coords)] }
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
				uacc += u64(unsafe { v.ptr[layout_offset_coords(v.layout, coords)] })
				if !c_order_advance(v.layout.shp, mut coords) {
					break
				}
			}
			return i64(uacc)
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset')
		}
	}
}

fn assert_views_bit_equal_f64(a TensorView[f64], b TensorView[f64]) {
	assert a.shape().equals(b.shape())
	if a.is_empty() {
		return
	}
	mut coords := [16]i64{}
	for {
		va := unsafe { a.ptr[layout_offset_coords(a.layout, coords)] }
		vb := unsafe { b.ptr[layout_offset_coords(b.layout, coords)] }
		assert math.f64_bits(va) == math.f64_bits(vb)
		if !c_order_advance(a.layout.shp, mut coords) {
			break
		}
	}
}

fn oracle_add_into_nd(mut dst TensorMutView[f64], ba TensorView[f64], bb TensorView[f64]) {
	if dst.is_empty() {
		return
	}
	mut coords := [16]i64{}
	for {
		oo := layout_offset_coords(dst.layout, coords)
		oa := layout_offset_coords(ba.layout, coords)
		ob := layout_offset_coords(bb.layout, coords)
		unsafe {
			dst.ptr[oo] = ba.ptr[oa] + bb.ptr[ob]
		}
		if !c_order_advance(dst.layout.shp, mut coords) {
			break
		}
	}
}

fn oracle_scale_into_nd(mut dst TensorMutView[f64], a TensorView[f64], factor f64) {
	if dst.is_empty() {
		return
	}
	mut coords := [16]i64{}
	for {
		oo := layout_offset_coords(dst.layout, coords)
		oa := layout_offset_coords(a.layout, coords)
		unsafe {
			dst.ptr[oo] = a.ptr[oa] * factor
		}
		if !c_order_advance(dst.layout.shp, mut coords) {
			break
		}
	}
}

fn oracle_axpy_into_nd(mut y TensorMutView[f64], alpha f64, x TensorView[f64], mode kernels.FpMode) {
	if y.is_empty() {
		return
	}
	mut coords := [16]i64{}
	for {
		oy := layout_offset_coords(y.layout, coords)
		ox := layout_offset_coords(x.layout, coords)
		vx := unsafe { x.ptr[ox] }
		vy := unsafe { y.ptr[oy] }
		unsafe {
			y.ptr[oy] = if mode == .strict {
				math.fma(alpha, vx, vy)
			} else {
				mul_f64_unfused(alpha, vx) + vy
			}
		}
		if !c_order_advance(y.layout.shp, mut coords) {
			break
		}
	}
}

fn test_ops_collapse_invariants_and_overflow_guards() {
	// Checked stride multiplication boundary guards (no signed overflow UB)
	assert !stride_merge_matches(1, 1, 1)
	assert stride_merge_matches(2, 0, 0)
	assert !stride_merge_matches(2, 0, 1)
	assert !stride_merge_matches(2, 1, 0)
	assert !stride_merge_matches(2, max_i64 / 2 + 1, max_i64)
	assert !stride_merge_matches(2, min_i64, 0)
	assert !stride_merge_matches(3, min_i64 / 3 - 1, min_i64)
	assert stride_merge_matches(2, -(i64(1) << 62), min_i64)
	assert stride_merge_matches(4, -3, -12)

	// Two adjacent broadcast (stride-0) axes merge; 0 vs non-0 never merges
	s3 := shape_3d(2, 3, 4)!
	st_zz := [i64(0), 0, 1]
	st_lb := [i64(3), 1, 0]
	defer {
		unsafe {
			st_zz.free()
			st_lb.free()
		}
	}
	b_zero_zero := from_shape_strides(s3, st_zz, 0, 4)!
	it_zz := collapse_layouts_1(b_zero_zero)
	assert it_zz.outer_ndim == 1
	assert it_zz.outer_dims[0] == 6 && it_zz.outer_s0[0] == 0
	assert it_zz.inner_len == 4 && it_zz.inner_s0 == 1

	// Simultaneous multi-operand condition: out & a merge axes 1..2, but b blocks merge at axis 2
	l_out := contiguous_layout(s3, .row_major)!
	l_a := contiguous_layout(s3, .row_major)!
	l_b := from_shape_strides(s3, st_lb, 0, 6)!
	it3 := collapse_layouts_3(l_out, l_a, l_b)
	assert it3.outer_ndim == 1
	assert it3.outer_dims[0] == 6
	assert it3.outer_s0[0] == 4 && it3.outer_s1[0] == 4 && it3.outer_s2[0] == 1
	assert it3.inner_len == 4 && it3.inner_s0 == 1 && it3.inner_s1 == 1 && it3.inner_s2 == 0

	// Singleton axes with extreme irrelevant strides (min_i64 / max_i64) are stripped cleanly
	d_sing := [i64(1), 3, 1, 4, 1]
	st_sing := [min_i64, i64(4), max_i64, i64(1), min_i64]
	defer {
		unsafe {
			d_sing.free()
			st_sing.free()
		}
	}
	l_sing := from_shape_strides(new_shape_i64(d_sing)!, st_sing, 0, 12)!
	it_sing := collapse_layouts_1(l_sing)
	assert it_sing.outer_ndim == 0 && it_sing.inner_len == 12 && it_sing.inner_s0 == 1

	// Empty layout collapses to inner_len == 0
	l_empty := contiguous_layout(shape_3d(2, 0, 4)!, .row_major)!
	it_empty := collapse_layouts_1(l_empty)
	assert it_empty.inner_len == 0 && it_empty.outer_ndim == 0

	// Rank-0 scalar layout with non-zero offset
	st_empty := []i64{}
	l_sc := from_shape_strides(scalar_shape(), st_empty, 3, 5)!
	it_sc := collapse_layouts_1(l_sc)
	assert it_sc.outer_ndim == 0 && it_sc.inner_len == 1 && it_sc.inner_s0 == 0 && it_sc.off0 == 3
}

fn test_ops_collapse_rank0_empty_and_rank16_oracle() {
	// Rank-0 scalar views with non-zero offsets
	mut buf_a := memory.buffer[f64](5)!
	mut buf_b := memory.buffer[f64](5)!
	mut buf_o := memory.buffer[f64](5)!
	mut buf_i := memory.buffer[i64](5)!
	defer {
		buf_a.destroy()
		buf_b.destroy()
		buf_o.destroy()
		buf_i.destroy()
	}
	for i in 0 .. 5 {
		buf_a.set(i, f64(i) * 1.5 + 0.25)!
		buf_b.set(i, f64(5 - i) * 0.5)!
		buf_o.set(i, -99.0)!
		buf_i.set(i, i64(i * 100 - 50))!
	}
	no_st := []i64{}
	l_off2 := from_shape_strides(scalar_shape(), no_st, 2, 5)!
	l_off3 := from_shape_strides(scalar_shape(), no_st, 3, 5)!
	l_off1 := from_shape_strides(scalar_shape(), no_st, 1, 5)!
	va0 := view_from_memory[f64](buf_a.as_view()!, l_off2)!
	vb0 := view_from_memory[f64](buf_b.as_view()!, l_off3)!
	vi0 := view_from_memory[i64](buf_i.as_view()!, l_off3)!
	mut vo0 := mut_view_from_memory[f64](buf_o.as_mut_view()!, l_off1)!
	assert math.f64_bits(sum_f64(va0, .strict, .reject)!) == math.f64_bits(oracle_sum_f64_nd(va0,
		.strict))
	assert math.f64_bits(sum_f64(va0, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_nd(va0,
		.approx))
	assert math.f64_bits(sum_compensated_f64(va0, .reject)!) == math.f64_bits(oracle_sum_comp_nd(va0,
		.reject)!)
	assert sum_i64(vi0, .checked)! == oracle_sum_i64_nd(vi0, .checked)!
	add_into_f64(mut vo0, va0, vb0, .forbid_overlap, .reject)!
	assert buf_o.at(1)! == buf_a.at(2)! + buf_b.at(3)!
	assert buf_o.at(0)! == -99.0 && buf_o.at(2)! == -99.0
	scale_into_f64(mut vo0, va0, -3.0, .forbid_overlap, .reject)!
	assert buf_o.at(1)! == buf_a.at(2)! * -3.0
	axpy_into_f64(mut vo0, 2.0, vb0, .strict, .forbid_overlap, .reject)!
	assert math.f64_bits(buf_o.at(1)!) == math.f64_bits(math.fma(2.0, buf_b.at(3)!, buf_a.at(2)! * -3.0))

	// Empty shapes across ops (0 mutations, 0.0 / 0 returns)
	mut te_a := zeros[f64](shape_3d(2, 0, 3)!, .row_major)!
	mut te_b := zeros[f64](shape_3d(1, 0, 3)!, .row_major)!
	mut te_o := zeros[f64](shape_3d(2, 0, 3)!, .row_major)!
	mut te_i := zeros[i64](shape_3d(2, 0, 3)!, .row_major)!
	defer {
		te_a.destroy()
		te_b.destroy()
		te_o.destroy()
		te_i.destroy()
	}
	assert sum_f64(te_a.as_view()!, .strict, .reject)! == 0.0
	assert sum_compensated_f64(te_a.as_view()!, .reject)! == 0.0
	assert sum_i64(te_i.as_view()!, .checked)! == 0
	mut te_omv := te_o.as_mut_view()!
	add_into_f64(mut te_omv, te_a.as_view()!, te_b.as_view()!, .forbid_overlap, .reject)!
	scale_into_f64(mut te_omv, te_a.as_view()!, 2.0, .forbid_overlap, .reject)!
	axpy_into_f64(mut te_omv, 2.0, te_a.as_view()!, .strict, .forbid_overlap, .reject)!

	// Rank 16 (max_rank) with interleaved singletons, broadcasts, and flips
	mut rng := random.seeded(random.seed_from_u64(0x16161616), .pcg32_v1)!
	d16 := [i64(1), 2, 1, 3, 1, 1, 2, 1, 2, 1, 1, 1, 3, 1, 2, 1]
	d16_b := [i64(1), 2, 1, 1, 1, 1, 2, 1, 1, 1, 1, 1, 3, 1, 1, 1]
	defer {
		unsafe {
			d16.free()
			d16_b.free()
		}
	}
	sh16 := new_shape_i64(d16)!
	sh16_b := new_shape_i64(d16_b)!
	mut v16_a := []f64{len: int(sh16.numel())}
	mut v16_b := []f64{len: int(sh16_b.numel())}
	mut v16_i := []i64{len: int(sh16.numel())}
	defer {
		unsafe {
			v16_a.free()
			v16_b.free()
			v16_i.free()
		}
	}
	for i in 0 .. v16_a.len {
		v16_a[i] = rng.uniform_f64(-5.0, 5.0)!
		v16_i[i] = i64(i * 7 - 500)
	}
	for i in 0 .. v16_b.len {
		v16_b[i] = rng.uniform_f64(-3.0, 3.0)!
	}
	mut t16_a := from_slice[f64](v16_a, sh16, .row_major)!
	mut t16_b := from_slice[f64](v16_b, sh16_b, .row_major)!
	mut t16_i := from_slice[i64](v16_i, sh16, .row_major)!
	mut t16_out := zeros[f64](sh16, .row_major)!
	mut t16_ref := zeros[f64](sh16, .row_major)!
	defer {
		t16_a.destroy()
		t16_b.destroy()
		t16_i.destroy()
		t16_out.destroy()
		t16_ref.destroy()
	}
	fa := t16_a.as_view()!.flip_axis(3)!.flip_axis(14)!
	fb := t16_b.as_view()!.flip_axis(6)!
	fi := t16_i.as_view()!.flip_axis(3)!.flip_axis(14)!
	assert math.f64_bits(sum_f64(fa, .strict, .reject)!) == math.f64_bits(oracle_sum_f64_nd(fa,
		.strict))
	assert math.f64_bits(sum_f64(fa, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_nd(fa,
		.approx))
	assert math.f64_bits(sum_compensated_f64(fa, .reject)!) == math.f64_bits(oracle_sum_comp_nd(fa,
		.reject)!)
	assert sum_i64(fi, .checked)! == oracle_sum_i64_nd(fi, .checked)!
	assert sum_i64(fi, .saturating)! == oracle_sum_i64_nd(fi, .saturating)!
	assert sum_i64(fi, .wrapping)! == oracle_sum_i64_nd(fi, .wrapping)!
	mut omv16 := t16_out.as_mut_view()!
	mut rmv16 := t16_ref.as_mut_view()!
	add_into_f64(mut omv16, fa, fb, .forbid_overlap, .reject)!
	oracle_add_into_nd(mut rmv16, fa, fb.broadcast_to(sh16)!)
	assert_views_bit_equal_f64(t16_out.as_view()!, t16_ref.as_view()!)
}

fn test_ops_collapse_differential_matrix_and_atomicity() {
	mut rng := random.seeded(random.seed_from_u64(0xad160001), .pcg32_v1)!
	n4 := 4 * 5 * 6 * 7
	mut va := []f64{len: n4}
	mut vb := []f64{len: n4}
	mut vi := []i64{len: n4}
	defer {
		unsafe {
			va.free()
			vb.free()
			vi.free()
		}
	}
	for i in 0 .. n4 {
		va[i] = rng.uniform_f64(-10.0, 10.0)!
		vb[i] = rng.uniform_f64(-10.0, 10.0)!
		vi[i] = i64((i % 97) - 48)
	}
	sh4 := shape_4d(4, 5, 6, 7)!
	mut ta := from_slice[f64](va, sh4, .row_major)!
	mut tb := from_slice[f64](vb, sh4, .row_major)!
	mut ti := from_slice[i64](vi, sh4, .row_major)!
	defer {
		ta.destroy()
		tb.destroy()
		ti.destroy()
	}

	// Case 1: 4D transposed (0, 2, 1, 3) + flipped + sliced with step=2 and non-zero offset
	perm := [0, 2, 1, 3]
	defer {
		unsafe { perm.free() }
	}
	v_tr := ta.as_view()!.transpose(perm)!.slice_axis(1, 1, 6, 2)!.flip_axis(2)!.flip_axis(3)!
	v_tr_b := tb.as_view()!.transpose(perm)!.slice_axis(1, 0, 5, 2)!.flip_axis(3)!
	vi_tr := ti.as_view()!.transpose(perm)!.slice_axis(1, 1, 6, 2)!.flip_axis(2)!.flip_axis(3)!
	mut out1 := zeros[f64](v_tr.shape(), .row_major)!
	mut ref1 := zeros[f64](v_tr.shape(), .row_major)!
	defer {
		out1.destroy()
		ref1.destroy()
	}
	assert math.f64_bits(sum_f64(v_tr, .strict, .reject)!) == math.f64_bits(oracle_sum_f64_nd(v_tr,
		.strict))
	assert math.f64_bits(sum_f64(v_tr, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_nd(v_tr,
		.approx))
	assert math.f64_bits(sum_compensated_f64(v_tr, .reject)!) == math.f64_bits(oracle_sum_comp_nd(v_tr,
		.reject)!)
	assert sum_i64(vi_tr, .checked)! == oracle_sum_i64_nd(vi_tr, .checked)!
	assert sum_i64(vi_tr, .saturating)! == oracle_sum_i64_nd(vi_tr, .saturating)!
	assert sum_i64(vi_tr, .wrapping)! == oracle_sum_i64_nd(vi_tr, .wrapping)!

	mut omv1 := out1.as_mut_view()!
	mut rmv1 := ref1.as_mut_view()!
	add_into_f64(mut omv1, v_tr, v_tr_b, .forbid_overlap, .reject)!
	oracle_add_into_nd(mut rmv1, v_tr, v_tr_b)
	assert_views_bit_equal_f64(out1.as_view()!, ref1.as_view()!)

	// Non-contiguous destination (flipped & col_major)
	mut out_f := zeros[f64](v_tr.shape(), .col_major)!
	mut ref_f := zeros[f64](v_tr.shape(), .col_major)!
	defer {
		out_f.destroy()
		ref_f.destroy()
	}
	mut of_mv := out_f.as_mut_view()!
	mut of_flip := of_mv.flip_axis_mut(0)!
	mut rf_mv := ref_f.as_mut_view()!
	mut rf_flip := rf_mv.flip_axis_mut(0)!
	scale_into_f64(mut of_flip, v_tr, -1.75, .forbid_overlap, .reject)!
	oracle_scale_into_nd(mut rf_flip, v_tr, -1.75)
	assert_views_bit_equal_f64(out_f.as_view()!, ref_f.as_view()!)

	axpy_into_f64(mut of_flip, 1.0 + math.pow(2.0, -27.0), v_tr_b, .strict, .forbid_overlap,
		.reject)!
	oracle_axpy_into_nd(mut rf_flip, 1.0 + math.pow(2.0, -27.0), v_tr_b, .strict)
	assert_views_bit_equal_f64(out_f.as_view()!, ref_f.as_view()!)

	axpy_into_f64(mut of_flip, 1.0 + math.pow(2.0, -27.0), v_tr_b, .approx, .forbid_overlap,
		.reject)!
	oracle_axpy_into_nd(mut rf_flip, 1.0 + math.pow(2.0, -27.0), v_tr_b, .approx)
	assert_views_bit_equal_f64(out_f.as_view()!, ref_f.as_view()!)

	// Case 2: All broadcast patterns (sa=0/sb=1, sa=1/sb=0, sa=0/sb=0) + broadcast sum_i64
	b_row_vals := [1.25, -2.5, 3.75, 0.5, -1.5, 2.25, -0.75, 4.0]
	b_col_vals := [10.0, -20.0, 30.0]
	b_sc_vals := [7.5]
	b_i_vals := [i64(max_i64 / 4), i64(-3)]
	defer {
		unsafe {
			b_row_vals.free()
			b_col_vals.free()
			b_sc_vals.free()
			b_i_vals.free()
		}
	}
	mut tr := from_slice[f64](b_row_vals, shape_3d(2, 1, 4)!, .row_major)!
	mut tc := from_slice[f64](b_col_vals, shape_3d(1, 3, 1)!, .row_major)!
	mut ts := from_slice[f64](b_sc_vals, shape_3d(1, 1, 1)!, .row_major)!
	mut tbi := from_slice[i64](b_i_vals, shape_3d(2, 1, 1)!, .row_major)!
	sh_bc := shape_3d(2, 3, 4)!
	mut bc_out := zeros[f64](sh_bc, .row_major)!
	mut bc_ref := zeros[f64](sh_bc, .row_major)!
	defer {
		tr.destroy()
		tc.destroy()
		ts.destroy()
		tbi.destroy()
		bc_out.destroy()
		bc_ref.destroy()
	}
	mut bco := bc_out.as_mut_view()!
	mut bcr := bc_ref.as_mut_view()!
	// sa=1, sb=0 (after broadcast)
	add_into_f64(mut bco, tr.as_view()!, tc.as_view()!, .forbid_overlap, .reject)!
	oracle_add_into_nd(mut bcr, tr.as_view()!.broadcast_to(sh_bc)!, tc.as_view()!.broadcast_to(sh_bc)!)
	assert_views_bit_equal_f64(bc_out.as_view()!, bc_ref.as_view()!)
	// sa=0, sb=1
	add_into_f64(mut bco, tc.as_view()!, tr.as_view()!, .forbid_overlap, .reject)!
	oracle_add_into_nd(mut bcr, tc.as_view()!.broadcast_to(sh_bc)!, tr.as_view()!.broadcast_to(sh_bc)!)
	assert_views_bit_equal_f64(bc_out.as_view()!, bc_ref.as_view()!)
	// sa=0, sb=0
	add_into_f64(mut bco, ts.as_view()!.broadcast_to(sh_bc)!, tc.as_view()!.broadcast_to(sh_bc)!,
		.forbid_overlap, .reject)!
	oracle_add_into_nd(mut bcr, ts.as_view()!.broadcast_to(sh_bc)!, tc.as_view()!.broadcast_to(sh_bc)!)
	assert_views_bit_equal_f64(bc_out.as_view()!, bc_ref.as_view()!)
	// scale & axpy with broadcast (inner stride 0) input
	scale_into_f64(mut bco, tc.as_view()!.broadcast_to(sh_bc)!, 3.5, .forbid_overlap,
		.reject)!
	oracle_scale_into_nd(mut bcr, tc.as_view()!.broadcast_to(sh_bc)!, 3.5)
	assert_views_bit_equal_f64(bc_out.as_view()!, bc_ref.as_view()!)
	axpy_into_f64(mut bco, -0.5, tc.as_view()!.broadcast_to(sh_bc)!, .strict, .forbid_overlap,
		.reject)!
	oracle_axpy_into_nd(mut bcr, -0.5, tc.as_view()!.broadcast_to(sh_bc)!, .strict)
	assert_views_bit_equal_f64(bc_out.as_view()!, bc_ref.as_view()!)
	// sum_f64 & sum_i64 on inner-stride-0 broadcast view
	bv_f := tc.as_view()!.broadcast_to(sh_bc)!
	assert math.f64_bits(sum_f64(bv_f, .strict, .reject)!) == math.f64_bits(oracle_sum_f64_nd(bv_f,
		.strict))
	assert math.f64_bits(sum_f64(bv_f, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_nd(bv_f,
		.approx))
	assert math.f64_bits(sum_compensated_f64(bv_f, .reject)!) == math.f64_bits(oracle_sum_comp_nd(bv_f,
		.reject)!)
	bv_i := tbi.as_view()!.broadcast_to(sh_bc)!
	if _ := sum_i64(bv_i, .checked) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	assert sum_i64(bv_i, .saturating)! == oracle_sum_i64_nd(bv_i, .saturating)!
	assert sum_i64(bv_i, .wrapping)! == oracle_sum_i64_nd(bv_i, .wrapping)!

	// Case 3: In-place .allow_overlap success (bit-exact vs oracle) & late-element error atomicity
	// with non-zero prefix so any premature write before preflight failure is detected.
	mut tin := full[f64](shape_3d(2, 3, 4)!, 5.0, .row_major)!
	mut tin_ref := full[f64](shape_3d(2, 3, 4)!, 5.0, .row_major)!
	mut tbad := full[f64](shape_3d(2, 3, 4)!, 1.0, .row_major)!
	defer {
		tin.destroy()
		tin_ref.destroy()
		tbad.destroy()
	}
	mut tin_mv := tin.as_mut_view()!
	mut tin_ref_mv := tin_ref.as_mut_view()!
	// Successful in-place .allow_overlap on sliced non-contiguous views
	mut tin_sl := tin_mv.slice_axis_mut(1, 0, 2, 1)!
	mut tin_ref_sl := tin_ref_mv.slice_axis_mut(1, 0, 2, 1)!
	tbad_sl := tbad.as_view()!.slice_axis(1, 0, 2, 1)!
	add_into_f64(mut tin_sl, tin_sl.as_view()!, tbad_sl, .allow_overlap, .reject)!
	oracle_add_into_nd(mut tin_ref_sl, tin_ref_sl.as_view()!, tbad_sl)
	assert_views_bit_equal_f64(tin.as_view()!, tin_ref.as_view()!)
	scale_into_f64(mut tin_sl, tin_sl.as_view()!, 2.0, .allow_overlap, .reject)!
	oracle_scale_into_nd(mut tin_ref_sl, tin_ref_sl.as_view()!, 2.0)
	assert_views_bit_equal_f64(tin.as_view()!, tin_ref.as_view()!)
	axpy_into_f64(mut tin_sl, 0.5, tin_sl.as_view()!, .strict, .allow_overlap, .reject)!
	oracle_axpy_into_nd(mut tin_ref_sl, 0.5, tin_ref_sl.as_view()!, .strict)
	assert_views_bit_equal_f64(tin.as_view()!, tin_ref.as_view()!)

	// Late-element overflow atomicity with non-zero prefix (tbad == 1.0 everywhere except last = 1e308)
	tin.fill(5.0)!
	tin.set_3d(1, 2, 3, 1e308)!
	tbad.set_3d(1, 2, 3, 1e308)!
	if _ := add_into_f64(mut tin_mv, tin.as_view()!, tbad.as_view()!, .allow_overlap,
		.reject)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i0 := i64(0); i0 < 2; i0++ {
		for i1 := i64(0); i1 < 3; i1++ {
			for i2 := i64(0); i2 < 4; i2++ {
				expected := if i0 == 1 && i1 == 2 && i2 == 3 { 1e308 } else { 5.0 }
				assert math.f64_bits(tin.at_3d(i0, i1, i2)!) == math.f64_bits(expected)
			}
		}
	}
	if _ := axpy_into_f64(mut tin_mv, 2.0, tbad.as_view()!, .strict, .forbid_overlap,
		.reject)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i0 := i64(0); i0 < 2; i0++ {
		for i1 := i64(0); i1 < 3; i1++ {
			for i2 := i64(0); i2 < 4; i2++ {
				expected := if i0 == 1 && i1 == 2 && i2 == 3 { 1e308 } else { 5.0 }
				assert math.f64_bits(tin.at_3d(i0, i1, i2)!) == math.f64_bits(expected)
			}
		}
	}
	// Late-element NaN atomicity on strided scale_into_f64 and sum_f64
	mut t_sc_out := full[f64](shape_3d(2, 2, 4)!, 9.0, .row_major)!
	defer {
		t_sc_out.destroy()
	}
	tbad.set_3d(1, 1, 3, math.nan())!
	tbad_nan_sl := tbad.as_view()!.slice_axis(1, 0, 2, 1)!
	mut t_sc_mv := t_sc_out.as_mut_view()!
	if _ := scale_into_f64(mut t_sc_mv, tbad_nan_sl, 3.0, .forbid_overlap, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for i0 := i64(0); i0 < 2; i0++ {
		for i1 := i64(0); i1 < 2; i1++ {
			for i2 := i64(0); i2 < 4; i2++ {
				assert math.f64_bits(t_sc_out.at_3d(i0, i1, i2)!) == math.f64_bits(9.0)
			}
		}
	}
	if _ := sum_f64(tbad_nan_sl, .strict, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}

	// Case 4: .approx lane-carry across outer iterations for s0==1 (n=5), generic s0==2 (n=5), and s0==0 (n=3)
	mut v_lc := []f64{len: 3 * 12}
	defer {
		unsafe { v_lc.free() }
	}
	for i in 0 .. v_lc.len {
		v_lc[i] = rng.uniform_f64(-100.0, 100.0)!
	}
	mut t_lc := from_slice[f64](v_lc, shape_2d(3, 12)!, .row_major)!
	defer {
		t_lc.destroy()
	}
	// s0 == 1, n == 5 (outer stride 12 != 5)
	lc_s1 := t_lc.as_view()!.slice_axis(1, 0, 5, 1)!
	assert math.f64_bits(sum_f64(lc_s1, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_nd(lc_s1,
		.approx))
	// generic s0 == 2, n == 5
	lc_s2 := t_lc.as_view()!.slice_axis(1, 0, 10, 2)!
	assert math.f64_bits(sum_f64(lc_s2, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_nd(lc_s2,
		.approx))
	// s0 == 0, n == 3 (misaligned lane carry on broadcast inner axis)
	lc_s0 := t_lc.as_view()!.slice_axis(1, 0, 1, 1)!.broadcast_to(shape_2d(3, 3)!)!
	assert math.f64_bits(sum_f64(lc_s0, .approx, .reject)!) == math.f64_bits(oracle_sum_f64_nd(lc_s0,
		.approx))
}

fn test_ops_empty_output_rejects_nonempty_nan_operands() {
	mut t_emp_row := zeros[f64](shape_2d(0, 1)!, .row_major)!
	mut t_emp_col := zeros[f64](shape_2d(1, 0)!, .row_major)!
	mut t_nan := full[f64](shape_2d(1, 1)!, math.nan(), .row_major)!
	mut t_out_r := zeros[f64](shape_2d(0, 1)!, .row_major)!
	mut t_out_c := zeros[f64](shape_2d(1, 0)!, .row_major)!
	defer {
		t_emp_row.destroy()
		t_emp_col.destroy()
		t_nan.destroy()
		t_out_r.destroy()
		t_out_c.destroy()
	}
	mut omv_r := t_out_r.as_mut_view()!
	mut omv_c := t_out_c.as_mut_view()!

	// add_into_f64 under .reject must reject non-empty NaN operand even when broadcasted output is empty.
	if _ := add_into_f64(mut omv_r, t_emp_row.as_view()!, t_nan.as_view()!, .forbid_overlap,
		.reject)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := add_into_f64(mut omv_r, t_nan.as_view()!, t_emp_row.as_view()!, .forbid_overlap,
		.reject)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	// .propagate permits NaN on empty output.
	add_into_f64(mut omv_r, t_emp_row.as_view()!, t_nan.as_view()!, .forbid_overlap, .propagate)!

	// matmul_into_f64 under .reject must reject non-empty NaN operand when m == 0 or n == 0.
	if _ := matmul_into_f64(mut omv_r, t_emp_row.as_view()!, t_nan.as_view()!, .strict,
		.reject)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	if _ := matmul_into_f64(mut omv_c, t_nan.as_view()!, t_emp_col.as_view()!, .strict,
		.reject)
	{
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	matmul_into_f64(mut omv_r, t_emp_row.as_view()!, t_nan.as_view()!, .strict, .propagate)!
}
