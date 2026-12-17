module quantized

import base.errors
import kernels.bits
import kernels.numeric
import math
import tensor

fn assert_err_code(err IError, expected int) {
	code := errors.code_of(err)
	errors.destroy_error(err)
	assert code == expected
}

fn test_scale_validation_and_zero_value() {
	z := Scale{}
	assert !z.is_valid()
	assert z.value() == 0.0
	assert z.inv_value() == 0.0
	assert z.qmin() == 0
	assert z.qmax() == 0

	if _ := z.quantize_scalar(1.0, .nearest_even, .reject) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}
	if _ := z.dequantize_scalar(0) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}

	if _ := new_scale(0.0, 0, .i8, .symmetric) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	if _ := new_scale(-1.0, 0, .i8, .symmetric) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	if _ := new_scale(math.nan(), 0, .i8, .symmetric) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	if _ := new_scale(math.inf(1), 0, .i8, .symmetric) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	// Subnormal whose reciprocal overflows f64
	if _ := new_scale(1e-320, 0, .i8, .symmetric) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	if _ := new_scale(0.5, 1, .i8, .symmetric) {
		assert false
	} else {
		assert_err_code(err, err_invalid_zero_point)
	}
	if _ := new_scale(0.5, 256, .u8, .affine) {
		assert false
	} else {
		assert_err_code(err, err_invalid_zero_point)
	}
	if _ := new_scale(0.5, -1, .u8, .affine) {
		assert false
	} else {
		assert_err_code(err, err_invalid_zero_point)
	}
	if _ := new_scale(0.5, 0, .u8, .symmetric) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
}

fn test_scheme_policies_and_rounding_modes() {
	bad_scheme := QuantScheme{}
	if _ := bad_scheme.validate() {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	if _ := symmetric_i8_scheme(.nearest_even, .propagate) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	if _ := per_channel_symmetric_i8_scheme(-1, .nearest_even, .reject) {
		assert false
	} else {
		assert_err_code(err, err_invalid_shape)
	}

	sc := new_scale(1.0, 0, .i8, .symmetric) or {
		errors.destroy_error(err)
		assert false
		return
	}
	halves := [1.5, 2.5, -1.5, -2.5]
	defer {
		unsafe { halves.free() }
	}
	even_exp := [i32(2), 2, -2, -2]
	away_exp := [i32(2), 3, -2, -3]
	trunc_exp := [i32(1), 2, -1, -2]
	defer {
		unsafe {
			even_exp.free()
			away_exp.free()
			trunc_exp.free()
		}
	}
	for i in 0 .. halves.len {
		assert sc.quantize_scalar(halves[i], .nearest_even, .reject)! == even_exp[i]
		assert sc.quantize_scalar(halves[i], .nearest_away, .reject)! == away_exp[i]
		assert sc.quantize_scalar(halves[i], .trunc, .reject)! == trunc_exp[i]
	}
	// Just below 0.5 in IEEE-754 binary64 (0.49999999999999994) must round to 0 under .nearest_away, not 1.
	just_below_half := 0.49999999999999994
	assert sc.quantize_scalar(just_below_half, .nearest_away, .reject)! == 0
	assert sc.quantize_scalar(-just_below_half, .nearest_away, .reject)! == 0
	assert sc.quantize_scalar(0.5, .nearest_away, .reject)! == 1
	assert sc.quantize_scalar(-0.5, .nearest_away, .reject)! == -1

	// NaN / Inf and out-of-bounds dequantize
	if _ := sc.quantize_scalar(math.nan(), .nearest_even, .reject) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}
	if _ := sc.dequantize_scalar(-128) {
		assert false
	} else {
		assert_err_code(err, err_out_of_bounds)
	}
	if _ := sc.dequantize_scalar(128) {
		assert false
	} else {
		assert_err_code(err, err_out_of_bounds)
	}
}

fn test_from_raw_i8_symmetric_rejects_min_i8() {
	sc := new_scale(1.0, 0, .i8, .symmetric)!
	mut sym_params := per_tensor_params(sc)!
	defer {
		sym_params.destroy()
	}
	sym_scheme := symmetric_i8_scheme(.nearest_even, .reject)!
	bad_raw := [i8(1), i8(2), i8(-128), i8(3)]
	defer {
		unsafe { bad_raw.free() }
	}
	if _ := from_raw_i8(bad_raw, tensor.shape_1d(4)!, &sym_params, sym_scheme) {
		assert false
	} else {
		assert_err_code(err, err_out_of_bounds)
	}
}

fn assert_per_channel_at_i8(qm &QuantizedTensor) ! {
	idx00 := [0, 0]
	idx01 := [0, 1]
	idx10 := [1, 0]
	idx11 := [1, 1]
	defer {
		unsafe {
			idx00.free()
			idx01.free()
			idx10.free()
			idx11.free()
		}
	}
	assert qm.at_i8(idx00)! == 2
	assert qm.at_i8(idx01)! == 4
	assert qm.at_i8(idx10)! == 2
	assert qm.at_i8(idx11)! == 4
}

fn test_quantized_tensor_per_tensor_per_channel_and_atomicity() {
	sc_u8 := new_scale(1.0 / 255.0, 0, .u8, .affine)!
	mut p_u8 := per_tensor_params(sc_u8)!
	defer {
		p_u8.destroy()
	}
	sch_u8 := affine_u8_scheme(.nearest_even, .reject)!

	vals := [0.0, 0.5, 1.0]
	defer {
		unsafe { vals.free() }
	}
	mut t := tensor.from_slice[f64](vals, tensor.shape_1d(3)!, .row_major)!
	defer {
		t.destroy()
	}
	mut qt := quantize_f64(t.as_view()!, &p_u8, sch_u8)!
	defer {
		qt.destroy()
	}
	assert qt.at_raw_i64(0)! == 0
	assert qt.at_raw_i64(1)! == 128
	assert qt.at_raw_i64(2)! == 255

	// Per-channel axis 0: [2, 2]
	s0 := new_scale(0.5, 0, .i8, .symmetric)!
	s1 := new_scale(1.0, 0, .i8, .symmetric)!
	pc_scales := [s0, s1]
	defer {
		unsafe { pc_scales.free() }
	}
	mut pc_params := per_channel_params(0, pc_scales)!
	defer {
		pc_params.destroy()
	}
	pc_sch := per_channel_symmetric_i8_scheme(0, .nearest_even, .reject)!
	mat_vals := [1.0, 2.0, 2.0, 4.0]
	defer {
		unsafe { mat_vals.free() }
	}
	mut tm := tensor.from_slice[f64](mat_vals, tensor.shape_2d(2, 2)!, .row_major)!
	defer {
		tm.destroy()
	}
	mut qm := quantize_f64(tm.as_view()!, &pc_params, pc_sch)!
	defer {
		qm.destroy()
	}
	assert_per_channel_at_i8(&qm)!

	// Mismatched scheme vs params fails closed
	if _ := quantize_f64(tm.as_view()!, &pc_params, sch_u8) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	// Channel count mismatch fails closed
	mut tm3 := tensor.zeros[f64](tensor.shape_2d(3, 2)!, .row_major)!
	defer {
		tm3.destroy()
	}
	if _ := quantize_f64(tm3.as_view()!, &pc_params, pc_sch) {
		assert false
	} else {
		assert_err_code(err, err_invalid_shape)
	}

	// Error-atomic dequantize_into_f64 on shape mismatch
	mut dst := tensor.full[f64](tensor.shape_1d(4)!, 9.0, .row_major)!
	defer {
		dst.destroy()
	}
	mut mv := dst.as_mut_view()!
	if _ := qm.dequantize_into_f64(mut mv) {
		assert false
	} else {
		assert_err_code(err, err_shape_mismatch)
	}
	for i := i64(0); i < 4; i++ {
		assert dst.at_1d(i)! == 9.0
	}

	// Zero-sized quantized tensor lifecycle
	mut tz := tensor.zeros[f64](tensor.shape_2d(0, 3)!, .row_major)!
	defer {
		tz.destroy()
	}
	mut qz := quantize_f64(tz.as_view()!, &p_u8, sch_u8)!
	assert qz.is_valid()
	assert qz.numel() == 0
	qz.destroy()
	qz.destroy()
	assert !qz.is_valid()
}

fn test_calibration_methods_and_validation() {
	sch_sym := symmetric_i8_scheme(.nearest_even, .reject)!
	sch_u8 := affine_u8_scheme(.nearest_even, .reject)!

	s_mm := [-2.0, 0.0, 4.0]
	defer {
		unsafe { s_mm.free() }
	}
	sc_abs, _ := calibrate_f64(s_mm, CalibrationConfig{
		method:    .absmax
		scheme:    sch_sym
		min_scale: 0.001
	})!
	assert math.abs(sc_abs.value() - 4.0 / 127.0) < 1e-12

	s_const := [5.0, 5.0, 5.0]
	defer {
		unsafe { s_const.free() }
	}
	sc_const, rep_const := calibrate_f64(s_const, CalibrationConfig{
		method:    .minmax
		scheme:    sch_u8
		min_scale: 0.001
	})!
	assert sc_const.zero_point() == 0
	assert math.abs(sc_const.value() - 5.0 / 255.0) < 1e-12
	assert rep_const.max_abs_error == 0.0

	// All-zero uses min_scale
	s_zero := [0.0, 0.0, 0.0]
	defer {
		unsafe { s_zero.free() }
	}
	sc_zero, rep_zero := calibrate_f64(s_zero, CalibrationConfig{
		method:    .absmax
		scheme:    sch_sym
		min_scale: 0.001
	})!
	assert sc_zero.value() == 0.001
	assert rep_zero.sqnr_db == 0.0

	// Percentile clips outlier
	s_pct := [0.0, 1.0, 2.0, 3.0, 100.0]
	defer {
		unsafe { s_pct.free() }
	}
	sc_pct, rep_pct := calibrate_f64(s_pct, CalibrationConfig{
		method:        .percentile
		scheme:        sch_sym
		min_scale:     0.001
		percentile_lo: 0.0
		percentile_hi: 80.0
	})!
	assert sc_pct.value() < 100.0 / 127.0
	assert rep_pct.clipped_count == 1

	// Invalid configs
	empty_s := []f64{}
	if _, _ := calibrate_f64(empty_s, CalibrationConfig{
		method:    .absmax
		scheme:    sch_sym
		min_scale: 0.001
	})
	{
		assert false
	} else {
		assert_err_code(err, err_invalid_calibration)
	}
	if _, _ := calibrate_f64(s_mm, CalibrationConfig{
		method:        .percentile
		scheme:        sch_sym
		min_scale:     0.001
		percentile_lo: 90.0
		percentile_hi: 10.0
	})
	{
		assert false
	} else {
		assert_err_code(err, err_invalid_calibration)
	}
	if _, _ := calibrate_f64(s_mm, CalibrationConfig{
		method:     .mse_grid
		scheme:     sch_sym
		min_scale:  0.001
		grid_steps: 1
	})
	{
		assert false
	} else {
		assert_err_code(err, err_invalid_calibration)
	}
}

fn test_pack_golden_wire_crc32c_and_corruption() {
	// Golden q8_0_v1
	v8 := [1.0, -2.0, 0.5, 0.0, 4.0]
	defer {
		unsafe { v8.free() }
	}
	mut t8 := tensor.from_slice[f64](v8, tensor.shape_1d(5)!, .row_major)!
	defer {
		t8.destroy()
	}
	cfg8 := PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	}
	mut pw8 := pack_f64(t8.as_view()!, cfg8)!
	defer {
		pw8.destroy()
	}
	assert pw8.encoded_size_bytes()! == 44
	assert pw8.block_count() == 2
	assert pw8.crc32c() == u32(0x93bfde99)

	mut buf8 := pw8.encode_bytes()!
	defer {
		buf8.destroy()
	}
	assert buf8.len() == 44
	mut raw8 := []u8{len: 44}
	defer {
		unsafe { raw8.free() }
	}
	_ = pw8.encode_into(mut raw8)!
	mut dec8 := decode_packed(raw8)!
	defer {
		dec8.destroy()
	}
	assert dec8.crc32c() == u32(0x93bfde99)

	// Golden q4_0_v1
	v4 := [0.0, 7.0, -7.0, 3.5, 1.0]
	defer {
		unsafe { v4.free() }
	}
	mut t4 := tensor.from_slice[f64](v4, tensor.shape_1d(5)!, .row_major)!
	defer {
		t4.destroy()
	}
	cfg4 := PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	}
	mut pw4 := pack_f64(t4.as_view()!, cfg4)!
	defer {
		pw4.destroy()
	}
	assert pw4.encoded_size_bytes()! == 40
	assert pw4.block_count() == 2
	assert pw4.crc32c() == u32(0x58b7ace8)
	mut raw4 := []u8{len: 40}
	defer {
		unsafe { raw4.free() }
	}
	_ = pw4.encode_into(mut raw4)!
	// Header = 24 bytes, block 0 scale = 4 bytes -> bytes at 28,29; block 1 scale = 4 bytes -> bytes at 34,35
	assert raw4[28] == u8(0xf8)
	assert raw4[29] == u8(0xc1)
	assert raw4[34] == u8(0x8f)
	assert raw4[35] == u8(0x88)

	// Corruption precedence tests
	mut bad_magic := raw8.clone()
	defer {
		unsafe { bad_magic.free() }
	}
	bad_magic[0] = u8(`X`)
	if _ := decode_packed(bad_magic) {
		assert false
	} else {
		assert_err_code(err, err_corrupt_format)
	}

	mut bad_ver := raw8.clone()
	defer {
		unsafe { bad_ver.free() }
	}
	bad_ver[4] = 99
	if _ := decode_packed(bad_ver) {
		assert false
	} else {
		assert_err_code(err, err_unsupported_format)
	}

	mut bad_crc := raw8.clone()
	defer {
		unsafe { bad_crc.free() }
	}
	bad_crc[bad_crc.len - 1] ^= 0x01
	if _ := decode_packed(bad_crc) {
		assert false
	} else {
		assert_err_code(err, err_corrupt_format)
	}
}

fn test_dot_endpoints_u8_wide_and_gemv_atomic() {
	// Exact max_i32 / min_i32 endpoints
	// 16777216 * 127 + 16909320? Let's use 16909320 * 127 + 7 = 2147483647
	// Actually: 2147483647 = 16909320 * 127 + 7
	n_len := 16909321
	mut a := []i8{len: n_len, init: i8(127)}
	mut b := []i8{len: n_len, init: i8(1)}
	defer {
		unsafe {
			a.free()
			b.free()
		}
	}
	a[n_len - 1] = 7
	r_max := dot_i8_raw(a, b, .checked_i32)!
	assert r_max.raw_accum == i64(max_i32)

	a[n_len - 1] = 8
	if _ := dot_i8_raw(a, b, .checked_i32) {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
	r_i64 := dot_i8_raw(a, b, .checked_i64)!
	assert r_i64.raw_accum == i64(max_i32) + 1
	r_sat := dot_i8_raw(a, b, .saturating_i32)!
	assert r_sat.raw_accum == i64(max_i32)
	assert r_sat.overflow_count == 1

	// Affine u8 wide product: 255 * 255 = 65025
	sc_u8 := new_scale(1.0, 0, .u8, .affine)!
	mut p_u8 := per_tensor_params(sc_u8)!
	defer {
		p_u8.destroy()
	}
	sch_u8 := affine_u8_scheme(.nearest_even, .reject)!
	u_data := [u8(255)]
	defer {
		unsafe { u_data.free() }
	}
	mut qu := from_raw_u8(u_data, tensor.shape_1d(1)!, &p_u8, sch_u8)!
	defer {
		qu.destroy()
	}
	r_wide := dot_quantized(&qu, &qu, .checked_i32)!
	assert r_wide.raw_accum == 65025

	// Error-atomic GEMV on late-row overflow
	w_vals := [1.0, 1.0, 1e38, 1e38]
	x_vals := [1e280, 1e280]
	defer {
		unsafe {
			w_vals.free()
			x_vals.free()
		}
	}
	mut tw := tensor.from_slice[f64](w_vals, tensor.shape_2d(2, 2)!, .row_major)!
	mut tx := tensor.from_slice[f64](x_vals, tensor.shape_1d(2)!, .row_major)!
	mut tout := tensor.full[f64](tensor.shape_1d(2)!, 9.0, .row_major)!
	defer {
		tw.destroy()
		tx.destroy()
		tout.destroy()
	}
	mut pw := pack_f64(tw.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw.destroy()
	}
	mut omv := tout.as_mut_view()!
	if _ := gemv_packed_into_f64(mut omv, &pw, tx.as_view()!, .reject) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}
	assert tout.at_1d(0)! == 9.0
	assert tout.at_1d(1)! == 9.0
}

fn test_division_before_rounding_discriminates_from_reciprocal() {
	// Countergreen discriminating case: in binary64, 0.15 / 0.1 == 0x1.7ffffffffffffp+0 (< 1.5),
	// whereas 0.15 * (1.0 / 0.1) == 1.5. nearest_even MUST return 1 (division), not 2 (reciprocal).
	sc := new_scale(0.1, 0, .i8, .symmetric)!
	assert sc.quantize_scalar(0.15, .nearest_even, .reject)! == 1
	assert sc.quantize_scalar(-0.15, .nearest_even, .reject)! == -1
}

fn test_mse_grid_winner_and_tie_break() {
	// Countergreen discriminating case: symmetric i8, nearest_even, grid_steps=128, min_scale=0.001.
	// On [253, 254], scales 253/127 and 2.0 tie at squared error 1 -> tie-break picks larger (2.0).
	// On [253, 253, 254], scale 253/127 has squared error 1 vs 2.0's 2 -> must pick 253/127 (< 2.0).
	sch := symmetric_i8_scheme(.nearest_even, .reject)!
	cfg := CalibrationConfig{
		method:     .mse_grid
		scheme:     sch
		min_scale:  0.001
		grid_steps: 128
	}
	s_tie := [253.0, 254.0]
	s_win := [253.0, 253.0, 254.0]
	defer {
		unsafe {
			s_tie.free()
			s_win.free()
		}
	}
	sc_tie, _ := calibrate_f64(s_tie, cfg)!
	assert math.abs(sc_tie.value() - 2.0) < 1e-12
	sc_win, _ := calibrate_f64(s_win, cfg)!
	assert sc_win.value() < 2.0
	assert math.abs(sc_win.value() - 253.0 / 127.0) < 1e-3
}

fn test_dot_i8_prefix_overflow_vs_final_clamping() {
	// Countergreen discriminating case: 131,072 pairs (-128,-128) give prefix 2^31, followed by (-1,1)
	// giving exact final sum 2^31 - 1. checked_i32 MUST fail 66107; checked_i64 == 2147483647;
	// saturating_i32 clamps to 2147483647 then subtracts 1 -> 2147483646 with overflow_count == 1.
	n := 131073
	mut a := []i8{len: n, init: i8(-128)}
	mut b := []i8{len: n, init: i8(-128)}
	defer {
		unsafe {
			a.free()
			b.free()
		}
	}
	a[n - 1] = i8(-1)
	b[n - 1] = i8(1)
	if _ := dot_i8_raw(a, b, .checked_i32) {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
	r64 := dot_i8_raw(a, b, .checked_i64)!
	assert r64.raw_accum == i64(2147483647) && r64.overflow_count == 0
	rsat := dot_i8_raw(a, b, .saturating_i32)!
	assert rsat.raw_accum == i64(2147483646) && rsat.overflow_count == 1
}

fn test_dot_quantized_extreme_scales_order_independent() {
	// Regression: raw_accum=2, scale_a=2^1023, scale_b=2^-1022 -> exact 4.0 regardless of operand order.
	sa := new_scale(math.ldexp(1.0, 1023), 0, .i8, .symmetric)!
	sb := new_scale(math.ldexp(1.0, -1022), 0, .i8, .symmetric)!
	mut pa := per_tensor_params(sa)!
	mut pb := per_tensor_params(sb)!
	defer {
		pa.destroy()
		pb.destroy()
	}
	sch := symmetric_i8_scheme(.nearest_even, .reject)!
	raw := [i8(1), i8(1)]
	defer {
		unsafe { raw.free() }
	}
	mut qa := from_raw_i8(raw, tensor.shape_1d(2)!, &pa, sch)!
	mut qb := from_raw_i8(raw, tensor.shape_1d(2)!, &pb, sch)!
	defer {
		qa.destroy()
		qb.destroy()
	}
	r_ab := dot_quantized(&qa, &qb, .checked_i64)!
	r_ba := dot_quantized(&qb, &qa, .checked_i64)!
	assert r_ab.raw_accum == 2 && r_ab.value == 4.0
	assert r_ba.raw_accum == 2 && r_ba.value == 4.0
}

fn test_dequantize_into_f32_overflow_atomic() {
	// Regression: scale 2^127 with raw [0, 2] overflows f32 on element 1 -> must fail 66106 leaving dst untouched.
	sc := new_scale(math.ldexp(1.0, 127), 0, .i8, .symmetric)!
	mut params := per_tensor_params(sc)!
	defer {
		params.destroy()
	}
	sch := symmetric_i8_scheme(.nearest_even, .reject)!
	raw := [i8(0), i8(2)]
	defer {
		unsafe { raw.free() }
	}
	mut qt := from_raw_i8(raw, tensor.shape_1d(2)!, &params, sch)!
	mut dst := tensor.full[f32](tensor.shape_1d(2)!, f32(7.5), .row_major)!
	defer {
		qt.destroy()
		dst.destroy()
	}
	mut dmv := dst.as_mut_view()!
	if _ := qt.dequantize_into_f32(mut dmv) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}
	assert dst.at_1d(0)! == f32(7.5) && dst.at_1d(1)! == f32(7.5)
}

fn test_gemv_sum_overflow_code_and_overlap_denied() {
	// Regression 1: row 1 sum overflows in numeric.Accumulator (products finite) -> must return 66106, not 66101.
	w_arr := [0.0, 0.0, 1.0, 1.0]
	x_arr := [1e308, 1e308]
	defer {
		unsafe {
			w_arr.free()
			x_arr.free()
		}
	}
	mut tw := tensor.from_slice[f64](w_arr, tensor.shape_2d(2, 2)!, .row_major)!
	mut tx := tensor.from_slice[f64](x_arr, tensor.shape_1d(2)!, .row_major)!
	mut tout := tensor.full[f64](tensor.shape_1d(2)!, 5.0, .row_major)!
	defer {
		tw.destroy()
		tx.destroy()
		tout.destroy()
	}
	mut pw := pack_f64(tw.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  1.0
	})!
	defer {
		pw.destroy()
	}
	mut omv := tout.as_mut_view()!
	if _ := gemv_packed_into_f64(mut omv, &pw, tx.as_view()!, .reject) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}
	assert tout.at_1d(0)! == 5.0 && tout.at_1d(1)! == 5.0

	// Regression 2: overlapping out and x in gemv_packed_into_f64 must fail 66115 (err_overlap_denied).
	mut shared := tensor.full[f64](tensor.shape_1d(2)!, 1.0, .row_major)!
	defer {
		shared.destroy()
	}
	mut smv := shared.as_mut_view()!
	if _ := gemv_packed_into_f64(mut smv, &pw, shared.as_view()!, .reject) {
		assert false
	} else {
		assert_err_code(err, err_overlap_denied)
	}
}

fn test_pack_decode_subnormal_f32_scale_and_q8_min_i8_rejected() {
	v := [1.0, 2.0]
	defer {
		unsafe { v.free() }
	}
	mut t := tensor.from_slice[f64](v, tensor.shape_1d(2)!, .row_major)!
	defer {
		t.destroy()
	}
	mut pw := pack_f64(t.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw.destroy()
	}
	n := int(pw.encoded_size_bytes()!)
	mut raw := []u8{len: n}
	defer {
		unsafe { raw.free() }
	}
	_ = pw.encode_into(mut raw)!

	// Subnormal f32 scale 0x00000001 with valid CRC -> reciprocal overflows f32 -> 66102.
	mut sub_raw := raw.clone()
	defer {
		unsafe { sub_raw.free() }
	}
	sub_raw[24] = 0x01
	sub_raw[25] = 0x00
	sub_raw[26] = 0x00
	sub_raw[27] = 0x00
	crc_sub := bits.crc32c(sub_raw[..n - 4])
	sub_raw[n - 4] = u8(crc_sub & 0xff)
	sub_raw[n - 3] = u8((crc_sub >> 8) & 0xff)
	sub_raw[n - 2] = u8((crc_sub >> 16) & 0xff)
	sub_raw[n - 1] = u8((crc_sub >> 24) & 0xff)
	if _ := decode_packed(sub_raw) {
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}

	// q8_0 active lane 0x80 (-128) with valid CRC -> outside [-127, 127] -> 66109.
	mut bad_q := raw.clone()
	defer {
		unsafe { bad_q.free() }
	}
	bad_q[28] = 0x80
	crc_q := bits.crc32c(bad_q[..n - 4])
	bad_q[n - 4] = u8(crc_q & 0xff)
	bad_q[n - 3] = u8((crc_q >> 8) & 0xff)
	bad_q[n - 2] = u8((crc_q >> 16) & 0xff)
	bad_q[n - 1] = u8((crc_q >> 24) & 0xff)
	if _ := decode_packed(bad_q) {
		assert false
	} else {
		assert_err_code(err, err_corrupt_format)
	}
}

fn test_dot_i8_widening_large_negative_prefix_and_views() {
	// N = 200,000 all -128 -> exact i64 sum = 200,000 * 16,384 = 3,276,800,000 (> max_i32, 0 i32 wrap)
	n_big := 200000
	mut a_big := []i8{len: n_big, init: i8(-128)}
	mut b_big := []i8{len: n_big, init: i8(-128)}
	defer {
		unsafe {
			a_big.free()
			b_big.free()
		}
	}
	r_big64 := dot_i8_raw(a_big, b_big, .checked_i64)!
	assert r_big64.raw_accum == i64(3276800000)
	assert r_big64.overflow_count == 0
	if _ := dot_i8_raw(a_big, b_big, .checked_i32) {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
	r_big_sat := dot_i8_raw(a_big, b_big, .saturating_i32)!
	assert r_big_sat.raw_accum == i64(max_i32)
	assert r_big_sat.overflow_count == u64(n_big - 131071)

	// Negative prefix overflow at 132,105 products of (-128)*(127) = -16,256,
	// followed by +10 * 16,384 cancellation bringing final sum back inside [min_i32, max_i32].
	// checked_i32 MUST still reject with err_overflow (66107)!
	n_neg := 132115
	mut a_neg := []i8{len: n_neg, init: i8(-128)}
	mut b_neg := []i8{len: n_neg, init: i8(127)}
	defer {
		unsafe {
			a_neg.free()
			b_neg.free()
		}
	}
	for k in 132105 .. n_neg {
		b_neg[k] = i8(-128)
	}
	if _ := dot_i8_raw(a_neg, b_neg, .checked_i32) {
		assert false
	} else {
		assert_err_code(err, err_overflow)
	}
	r_neg64 := dot_i8_raw(a_neg, b_neg, .checked_i64)!
	assert r_neg64.raw_accum == i64(132105) * i64(-16256) + i64(10) * i64(16384)
	r_neg_sat := dot_i8_raw(a_neg, b_neg, .saturating_i32)!
	assert r_neg_sat.overflow_count == 1
	assert r_neg_sat.raw_accum == i64(min_i32) + i64(10) * i64(16384)

	// dot_i8_view: contiguous, non-zero offset slice, strided, flipped, broadcast, empty, errors
	mut va_data := []i8{len: 100}
	mut vb_data := []i8{len: 100}
	defer {
		unsafe {
			va_data.free()
			vb_data.free()
		}
	}
	for i in 0 .. 100 {
		va_data[i] = i8(((i * 37) % 256) - 128)
		vb_data[i] = i8(((i * 73 + 11) % 256) - 128)
	}
	mut ta := tensor.from_slice[i8](va_data, tensor.shape_1d(100)!, .row_major)!
	mut tb := tensor.from_slice[i8](vb_data, tensor.shape_1d(100)!, .row_major)!
	defer {
		ta.destroy()
		tb.destroy()
	}
	// Contiguous full
	r_v_full := dot_i8_view(ta.as_view()!, tb.as_view()!, .checked_i32)!
	r_s_full := dot_i8_raw(va_data, vb_data, .checked_i32)!
	assert r_v_full.raw_accum == r_s_full.raw_accum

	// Contiguous non-zero offset slice (length 45, non-multiple of 32)
	sa_off := ta.as_view()!.slice_axis(0, 7, 52, 1)!
	sb_off := tb.as_view()!.slice_axis(0, 13, 58, 1)!
	r_v_off := dot_i8_view(sa_off, sb_off, .checked_i64)!
	mut ref_off := i64(0)
	for i in 0 .. 45 {
		ref_off += i64(va_data[7 + i]) * i64(vb_data[13 + i])
	}
	assert r_v_off.raw_accum == ref_off

	// Strided (step 2 vs step 3) + flipped (negative stride)
	sa_str := ta.as_view()!.slice_axis(0, 2, 62, 2)!
	sb_str := tb.as_view()!.slice_axis(0, 1, 91, 3)!.flip_axis(0)!
	r_v_str := dot_i8_view(sa_str, sb_str, .checked_i32)!
	mut ref_str := i64(0)
	for i in 0 .. 30 {
		ref_str += i64(va_data[2 + i * 2]) * i64(vb_data[1 + (29 - i) * 3])
	}
	assert r_v_str.raw_accum == ref_str

	// Zero-stride broadcast
	mut t1 := tensor.full[i8](tensor.shape_1d(1)!, i8(-128), .row_major)!
	defer {
		t1.destroy()
	}
	bc_a := t1.as_view()!.broadcast_to(tensor.shape_1d(37)!)!
	bc_b := tb.as_view()!.slice_axis(0, 0, 37, 1)!
	r_v_bc := dot_i8_view(bc_a, bc_b, .checked_i64)!
	mut ref_bc := i64(0)
	for i in 0 .. 37 {
		ref_bc += i64(-128) * i64(vb_data[i])
	}
	assert r_v_bc.raw_accum == ref_bc

	// Empty view
	mut te := tensor.zeros[i8](tensor.shape_1d(0)!, .row_major)!
	defer {
		te.destroy()
	}
	r_empty := dot_i8_view(te.as_view()!, te.as_view()!, .checked_i32)!
	assert r_empty.raw_accum == 0 && r_empty.value == 0.0 && r_empty.overflow_count == 0

	// Fail-closed errors on dot_i8_view
	if _ := dot_i8_view(ta.as_view()!, tb.as_view()!, .unset) {
		assert false
	} else {
		assert_err_code(err, err_invalid_policy)
	}
	if _ := dot_i8_view(tensor.TensorView[i8]{}, tb.as_view()!, .checked_i32) {
		assert false
	} else {
		assert_err_code(err, err_uninitialized)
	}
	if _ := dot_i8_view(sa_off, tb.as_view()!, .checked_i32) {
		assert false
	} else {
		assert_err_code(err, err_shape_mismatch)
	}
	mut t2d := tensor.zeros[i8](tensor.shape_2d(2, 2)!, .row_major)!
	defer {
		t2d.destroy()
	}
	if _ := dot_i8_view(t2d.as_view()!, t2d.as_view()!, .checked_i32) {
		assert false
	} else {
		assert_err_code(err, err_invalid_shape)
	}
}

fn test_histogram_calibration_validation_tiebreak_and_edge_cases() {
	sch_sym := symmetric_i8_scheme(.nearest_even, .reject)!
	sch_u8 := affine_u8_scheme(.nearest_even, .reject)!
	sch_i8_aff := affine_i8_scheme(.nearest_even, .reject)!

	base_s := [-2.0, -0.5, 0.0, 0.5, 1.5, 4.0]
	defer {
		unsafe { base_s.free() }
	}
	// Invalid num_bins and grid_steps for histogram_mse and histogram_kl
	bad_mse_bins := [0, 15, 4097]
	defer {
		unsafe { bad_mse_bins.free() }
	}
	for b in bad_mse_bins {
		if _, _ := calibrate_f64(base_s, CalibrationConfig{
			method:     .histogram_mse
			scheme:     sch_sym
			min_scale:  0.001
			grid_steps: 16
			num_bins:   b
		})
		{
			assert false
		} else {
			assert_err_code(err, err_invalid_calibration)
		}
	}
	bad_kl_bins := [0, 128, 255, 4097]
	defer {
		unsafe { bad_kl_bins.free() }
	}
	for b in bad_kl_bins {
		if _, _ := calibrate_f64(base_s, CalibrationConfig{
			method:     .histogram_kl
			scheme:     sch_sym
			min_scale:  0.001
			grid_steps: 16
			num_bins:   b
		})
		{
			assert false
		} else {
			assert_err_code(err, err_invalid_calibration)
		}
	}
	hist_methods := [CalibrationMethod.histogram_mse, .histogram_kl]
	defer {
		unsafe { hist_methods.free() }
	}
	for m in hist_methods {
		if _, _ := calibrate_f64(base_s, CalibrationConfig{
			method:     m
			scheme:     sch_sym
			min_scale:  0.001
			grid_steps: 1
			num_bins:   256
		})
		{
			assert false
		} else {
			assert_err_code(err, err_invalid_calibration)
		}
		if _, _ := calibrate_f64(base_s, CalibrationConfig{
			method:     m
			scheme:     sch_sym
			min_scale:  0.0
			grid_steps: 16
			num_bins:   256
		})
		{
			assert false
		} else {
			assert_err_code(err, err_invalid_scale)
		}
		empty_s := []f64{}
		if _, _ := calibrate_f64(empty_s, CalibrationConfig{
			method:     m
			scheme:     sch_sym
			min_scale:  0.001
			grid_steps: 16
			num_bins:   256
		})
		{
			assert false
		} else {
			assert_err_code(err, err_invalid_calibration)
		}
		nan_s := [1.0, math.nan(), 2.0]
		if _, _ := calibrate_f64(nan_s, CalibrationConfig{
			method:     m
			scheme:     sch_sym
			min_scale:  0.001
			grid_steps: 16
			num_bins:   256
		})
		{
			assert false
		} else {
			assert_err_code(err, err_nan_or_inf)
		}
		unsafe { nan_s.free() }
		inf_s := [1.0, math.inf(-1), 2.0]
		if _, _ := calibrate_f64(inf_s, CalibrationConfig{
			method:     m
			scheme:     sch_sym
			min_scale:  0.001
			grid_steps: 16
			num_bins:   256
		})
		{
			assert false
		} else {
			assert_err_code(err, err_nan_or_inf)
		}
		unsafe { inf_s.free() }
	}

	// All-zero uses explicit min_scale floor; constant non-zero gives exact zero-error scale
	z_s := [0.0, 0.0, 0.0]
	c_s := [5.0, 5.0, 5.0]
	one_s := [3.5]
	neg_s := [-5.0, -2.0, -0.5, 0.0]
	two_s := [-4.0, -1.0, 0.0, 1.0, 2.0, 20.0]
	defer {
		unsafe {
			z_s.free()
			c_s.free()
			one_s.free()
			neg_s.free()
			two_s.free()
		}
	}
	for m in hist_methods {
		sc_z, rep_z := calibrate_f64(z_s, CalibrationConfig{
			method:     m
			scheme:     sch_sym
			min_scale:  0.0025
			grid_steps: 16
			num_bins:   256
		})!
		assert sc_z.value() == 0.0025 && rep_z.sqnr_db == 0.0

		sc_c, rep_c := calibrate_f64(c_s, CalibrationConfig{
			method:     m
			scheme:     sch_u8
			min_scale:  0.001
			grid_steps: 16
			num_bins:   256
		})!
		assert sc_c.zero_point() == 0 && math.abs(sc_c.value() - 5.0 / 255.0) < 1e-12
		assert rep_c.max_abs_error == 0.0

		sc_1, rep_1 := calibrate_f64(one_s, CalibrationConfig{
			method:     m
			scheme:     sch_sym
			min_scale:  0.001
			grid_steps: 16
			num_bins:   256
		})!
		assert math.abs(sc_1.value() - 3.5 / 127.0) < 1e-12 && rep_1.max_abs_error < 1e-12

		sc_neg, rep_neg := calibrate_f64(neg_s, CalibrationConfig{
			method:     m
			scheme:     sch_u8
			min_scale:  0.001
			grid_steps: 16
			num_bins:   256
		})!
		assert sc_neg.is_valid() && math.is_finite(rep_neg.mse)

		sc_two, rep_two := calibrate_f64(two_s, CalibrationConfig{
			method:     m
			scheme:     sch_i8_aff
			min_scale:  0.001
			grid_steps: 32
			num_bins:   256
		})!
		assert sc_two.is_valid() && math.is_finite(rep_two.mse)
	}

	// Deterministic tie-breaking for .histogram_mse matching .mse_grid (larger threshold wins ties)
	s_tie := [253.0, 254.0]
	s_win := [253.0, 253.0, 254.0]
	defer {
		unsafe {
			s_tie.free()
			s_win.free()
		}
	}
	hm_cfg := CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch_sym
		min_scale:  0.001
		grid_steps: 128
		num_bins:   256
	}
	sc_tie, _ := calibrate_f64(s_tie, hm_cfg)!
	assert math.abs(sc_tie.value() - 2.0) < 1e-12
	sc_win, _ := calibrate_f64(s_win, hm_cfg)!
	assert sc_win.value() < 2.0
	assert math.abs(sc_win.value() - 253.0 / 127.0) < 1e-3

	// Scale equivariance under tiny magnitudes ([253, 253, 254] * 2^-600): exact power-of-two
	// normalization prevents residual squaring underflow so 253 * 2^-600 wins over 254 * 2^-600.
	pow_tiny := math.ldexp(1.0, -600)
	tiny_eq := [253.0 * pow_tiny, 253.0 * pow_tiny, 254.0 * pow_tiny]
	defer {
		unsafe { tiny_eq.free() }
	}
	sc_teq, _ := calibrate_f64(tiny_eq, CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch_sym
		min_scale:  math.ldexp(1.0, -700)
		grid_steps: 128
		num_bins:   256
	})!
	assert sc_teq.value() < 2.0 * pow_tiny
	assert math.abs(sc_teq.value() - (253.0 * pow_tiny) / 127.0) < 1e-3 * pow_tiny

	// .trunc bin-mean overshoot regression ([-0.09, 0.09, 0.09]): clamping bin mean to observed
	// [bin_min, bin_max] prevents 0.09000000000000001 from truncating 0.09 down to 126.
	sch_trunc := symmetric_i8_scheme(.trunc, .reject)!
	trunc_s := [-0.09, 0.09, 0.09]
	defer {
		unsafe { trunc_s.free() }
	}
	sc_tr, rep_tr := calibrate_f64(trunc_s, CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch_trunc
		min_scale:  1e-6
		grid_steps: 32
		num_bins:   64
	})!
	assert math.abs(sc_tr.value() - 0.09 / 127.0) < 1e-15
	assert rep_tr.max_abs_error == 0.0

	// .nearest_away closed-form report check on exact half-step inputs [1.5, -1.5]
	sch_away := symmetric_i8_scheme(.nearest_away, .reject)!
	away_s := [-2.0, 2.0]
	defer {
		unsafe { away_s.free() }
	}
	sc_aw, rep_aw := calibrate_f64(away_s, CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch_away
		min_scale:  0.001
		grid_steps: 16
		num_bins:   32
	})!
	assert math.abs(sc_aw.value() - 2.0 / 127.0) < 1e-12
	assert rep_aw.max_abs_error < 1e-12 && rep_aw.clipped_count == 0

	// Closed-form KL discriminators:
	// (a) Symmetric KL tie-break on [127.5, 256.0] (B=256, G=2): both t=128 and t=256 give KL=0 -> t=256 wins.
	kl_tie := [127.5, 256.0]
	defer {
		unsafe { kl_tie.free() }
	}
	sc_kl_tie, _ := calibrate_f64(kl_tie, CalibrationConfig{
		method:     .histogram_kl
		scheme:     sch_sym
		min_scale:  0.001
		grid_steps: 2
		num_bins:   256
	})!
	assert math.abs(sc_kl_tie.value() - 256.0 / 127.0) < 1e-12

	// (b) Signed affine KL window selection (B=512, G=2): central 256-bin window [-127.5, 127.5] has KL=0
	// while full window has KL>0 -> exact scale=1.0, zp=128 (u8) / zp=0 (i8), clipped_count=6.
	kl_aff := [-256.0, -254.5, -254.5, -127.5, 127.5, 254.5, 254.5, 256.0]
	defer {
		unsafe { kl_aff.free() }
	}
	sc_kl_u8, rep_kl_u8 := calibrate_f64(kl_aff, CalibrationConfig{
		method:     .histogram_kl
		scheme:     sch_u8
		min_scale:  0.001
		grid_steps: 2
		num_bins:   512
	})!
	assert math.abs(sc_kl_u8.value() - 1.0) < 1e-12
	assert sc_kl_u8.zero_point() == 128
	assert rep_kl_u8.clipped_count == 7
	assert math.abs(rep_kl_u8.max_abs_error - 129.0) < 1e-12
	sc_kl_i8, rep_kl_i8 := calibrate_f64(kl_aff, CalibrationConfig{
		method:     .histogram_kl
		scheme:     sch_i8_aff
		min_scale:  0.001
		grid_steps: 2
		num_bins:   512
	})!
	assert math.abs(sc_kl_i8.value() - 1.0) < 1e-12
	assert sc_kl_i8.zero_point() == 0
	assert rep_kl_i8.clipped_count == 7

	// Large finite-energy inputs via public calibrate_f64 + zero-drift error precedence on [-1e308, 1e308]
	big_s := [-1e150, -5e149, 0.0, 5e149, 1e150]
	ext_s := [-1e308, -1e307, 0.0, 1e307, 1e308]
	welford_s := [1e308, 1e308, 1e308, 1e308, 1e308, -1e308, 1e308, 1e308, 1e308, 1e308]
	defer {
		unsafe {
			big_s.free()
			ext_s.free()
			welford_s.free()
		}
	}
	for m in hist_methods {
		sc_big, rep_big := calibrate_f64(big_s, CalibrationConfig{
			method:     m
			scheme:     sch_u8
			min_scale:  1.0
			grid_steps: 8
			num_bins:   512
		})!
		assert sc_big.is_valid() && math.is_finite(rep_big.mse)
	}
	// Affine [-1e308, 1e308] preserves HEAD error code 66102 (err_invalid_scale) on both minmax and histogram methods
	if _, _ := calibrate_f64(ext_s, CalibrationConfig{
		method:    .minmax
		scheme:    sch_u8
		min_scale: 1.0
	})
	{
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	if _, _ := calibrate_f64(ext_s, CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch_u8
		min_scale:  1.0
		grid_steps: 8
		num_bins:   256
	})
	{
		assert false
	} else {
		assert_err_code(err, err_invalid_scale)
	}
	// Welford online bin-mean fallback (N * absmax = +Inf) fits exact 1e308 / 127 without sum overflow
	sc_welf := fit_scale_from_f64(welford_s, CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch_sym
		min_scale:  1.0
		grid_steps: 8
		num_bins:   32
	})!
	assert math.abs(sc_welf.value() - 1e308 / 127.0) <= 1e295

	// calibrate_f32 and per-channel calibrate_tensor_f64 (including dead all-zero channel + error teardown)
	f32_s := [f32(-2.0), -0.5, 0.0, 0.5, 1.5, 4.0]
	defer {
		unsafe { f32_s.free() }
	}
	sc_f32, rep_f32 := calibrate_f32(f32_s, CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch_sym
		min_scale:  0.001
		grid_steps: 16
		num_bins:   64
	})!
	assert sc_f32.is_valid() && rep_f32.sample_count == 6

	pc_vals := [0.0, 0.0, 0.0, 0.0, -1.0, 0.5, 1.0, 8.0]
	pc_bad := [0.0, 1.0, 2.0, 3.0, -1.0, math.nan(), 1.0, 8.0]
	defer {
		unsafe {
			pc_vals.free()
			pc_bad.free()
		}
	}
	mut t_pc := tensor.from_slice[f64](pc_vals, tensor.shape_2d(2, 4)!, .row_major)!
	mut t_pc_bad := tensor.from_slice[f64](pc_bad, tensor.shape_2d(2, 4)!, .row_major)!
	defer {
		t_pc.destroy()
		t_pc_bad.destroy()
	}
	pc_sch := per_channel_symmetric_i8_scheme(0, .nearest_even, .reject)!
	mut prm_hm, rep_pc_hm := calibrate_tensor_f64(t_pc.as_view()!, CalibrationConfig{
		method:     .histogram_mse
		scheme:     pc_sch
		min_scale:  0.001
		grid_steps: 16
		num_bins:   64
	})!
	defer {
		prm_hm.destroy()
	}
	assert prm_hm.channel_count() == 2
	assert prm_hm.scale_at(0)!.value() == 0.001
	assert prm_hm.scale_at(1)!.value() > 0.001
	assert rep_pc_hm.sample_count == 8

	mut prm_kl, rep_pc_kl := calibrate_tensor_f64(t_pc.as_view()!, CalibrationConfig{
		method:     .histogram_kl
		scheme:     pc_sch
		min_scale:  0.001
		grid_steps: 16
		num_bins:   256
	})!
	defer {
		prm_kl.destroy()
	}
	assert prm_kl.scale_at(0)!.value() == 0.001
	assert rep_pc_kl.sample_count == 8

	// Per-channel late-channel NaN error teardown (0 leaks under -gc none LSan)
	if _, _ := calibrate_tensor_f64(t_pc_bad.as_view()!, CalibrationConfig{
		method:     .histogram_mse
		scheme:     pc_sch
		min_scale:  0.001
		grid_steps: 16
		num_bins:   64
	})
	{
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}
}

fn test_dequantize_scalar_and_at_reject_overflow_and_empty_flat_index_bounds() {
	// 1. Scale.dequantize_scalar and QuantizedTensor.dequantize_at must fail closed with err_nan_or_inf
	// when (q - zero_point) * scale overflows f64 to +/-Inf (matching dequantize_into_f64 / dequantize_f64).
	sc_huge := new_scale(1e308, 0, .i8, .symmetric)!
	assert sc_huge.dequantize_scalar(0)! == 0.0
	assert sc_huge.dequantize_scalar(1)! == 1e308
	assert sc_huge.dequantize_scalar(-1)! == -1e308
	if _ := sc_huge.dequantize_scalar(2) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}
	if _ := sc_huge.dequantize_scalar(-127) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}

	mut p_huge := per_tensor_params(sc_huge)!
	defer {
		p_huge.destroy()
	}
	sch_sym := symmetric_i8_scheme(.nearest_even, .reject)!
	raw_ov := [i8(1), i8(127)]
	defer {
		unsafe { raw_ov.free() }
	}
	mut qt_ov := from_raw_i8(raw_ov, tensor.shape_1d(2)!, &p_huge, sch_sym)!
	defer {
		qt_ov.destroy()
	}
	idx0 := [0]
	idx1 := [1]
	defer {
		unsafe {
			idx0.free()
			idx1.free()
		}
	}
	assert qt_ov.dequantize_at(idx0)! == 1e308
	if _ := qt_ov.dequantize_at(idx1) {
		assert false
	} else {
		assert_err_code(err, err_nan_or_inf)
	}

	// 2. Empty QuantizedTensor with huge preceding dims must reject out-of-bounds indices cleanly
	// without signed i64 multiplication overflow (enforced by make lsan with -fno-wrapv -fsanitize=undefined).
	s_emp := tensor.shape_4d(1_000_000_000, 1_000_000_000, 1_000_000_000, 0)!
	sc_one := new_scale(1.0, 0, .i8, .symmetric)!
	mut p_one := per_tensor_params(sc_one)!
	defer {
		p_one.destroy()
	}
	empty_i8 := []i8{}
	mut qt_emp := from_raw_i8(empty_i8, s_emp, &p_one, sch_sym)!
	defer {
		qt_emp.destroy()
	}
	huge_idx := [999_999_999, 999_999_999, 999_999_999, 0]
	defer {
		unsafe { huge_idx.free() }
	}
	if _ := qt_emp.dequantize_at(huge_idx) {
		assert false
	} else {
		assert_err_code(err, err_out_of_bounds)
	}

	// 3. quantize_f64 and quantize_f32 must enforce check_scratch_cap before allocating and use fallible
	// memory.buffer[u8] directly: [max_int] fails with err_limit_exceeded and [max_int - 64] fails cleanly
	// with err_allocation_failed (no infallible []u8 panic).
	mut t1_64 := tensor.full[f64](tensor.shape_1d(1)!, 1.0, .row_major)!
	mut t1_32 := tensor.full[f32](tensor.shape_1d(1)!, f32(1.0), .row_major)!
	defer {
		t1_64.destroy()
		t1_32.destroy()
	}
	huge_bcast := tensor.shape_1d(i64(max_int))!
	bv64 := t1_64.as_view()!.broadcast_to(huge_bcast)!
	bv32 := t1_32.as_view()!.broadcast_to(huge_bcast)!
	if _ := quantize_f64(bv64, &p_one, sch_sym) {
		assert false
	} else {
		assert_err_code(err, err_limit_exceeded)
	}
	if _ := quantize_f32(bv32, &p_one, sch_sym) {
		assert false
	} else {
		assert_err_code(err, err_limit_exceeded)
	}
	oom_bcast := tensor.shape_1d(i64(max_int) - i64(64))!
	oom64 := t1_64.as_view()!.broadcast_to(oom_bcast)!
	oom32 := t1_32.as_view()!.broadcast_to(oom_bcast)!
	if _ := quantize_f64(oom64, &p_one, sch_sym) {
		assert false
	} else {
		assert_err_code(err, err_allocation_failed)
	}
	if _ := quantize_f32(oom32, &p_one, sch_sym) {
		assert false
	} else {
		assert_err_code(err, err_allocation_failed)
	}

	// 4. Sibling calibration and pack entrypoints must also use fallible memory.buffer scratch
	// (broadcasting a single value to [2^59] passes check_scratch_cap and returns err_allocation_failed).
	oom_f64_shp := tensor.shape_1d(i64(u64(1) << 59))!
	oom_f64_v := t1_64.as_view()!.broadcast_to(oom_f64_shp)!
	oom_f32_v := t1_32.as_view()!.broadcast_to(oom_f64_shp)!
	if _, _ := calibrate_tensor_f64(oom_f64_v, CalibrationConfig{
		method:    .absmax
		scheme:    sch_sym
		min_scale: 0.001
	})
	{
		assert false
	} else {
		assert_err_code(err, err_allocation_failed)
	}
	oom_pc_shp := tensor.shape_2d(2, i64(u64(1) << 59))!
	oom_pc_v := t1_64.as_view()!.broadcast_to(oom_pc_shp)!
	pc_sch0 := per_channel_symmetric_i8_scheme(0, .nearest_even, .reject)!
	if _, _ := calibrate_tensor_f64(oom_pc_v, CalibrationConfig{
		method:    .absmax
		scheme:    pc_sch0
		min_scale: 0.001
	})
	{
		assert false
	} else {
		assert_err_code(err, err_allocation_failed)
	}
	pc_cfg_oom := PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	}
	if _ := pack_f64(oom_f64_v, pc_cfg_oom) {
		assert false
	} else {
		assert_err_code(err, err_allocation_failed)
	}
	if _ := pack_f32(oom_f32_v, pc_cfg_oom) {
		assert false
	} else {
		assert_err_code(err, err_allocation_failed)
	}
}

fn test_dot_quantized_commutative_max_f64_boundary_and_mse_grid_tiny_scale() {
	// 1. dot_quantized must be strictly commutative and avoid spurious double-rounding overflow at max_f64:
	// exact 3 * 1.334 * 4.491986843733922e307 == max_f64 in both operand orders.
	sa := new_scale(1.334, 0, .i8, .symmetric)!
	sb := new_scale(4.491986843733922e307, 0, .i8, .symmetric)!
	mut pa := per_tensor_params(sa)!
	mut pb := per_tensor_params(sb)!
	defer {
		pa.destroy()
		pb.destroy()
	}
	sch := symmetric_i8_scheme(.nearest_even, .reject)!
	ra := [i8(3)]
	rb := [i8(1)]
	defer {
		unsafe {
			ra.free()
			rb.free()
		}
	}
	mut qa := from_raw_i8(ra, tensor.shape_1d(1)!, &pa, sch)!
	mut qb := from_raw_i8(rb, tensor.shape_1d(1)!, &pb, sch)!
	defer {
		qa.destroy()
		qb.destroy()
	}
	r_ab := dot_quantized(&qa, &qb, .checked_i64)!
	r_ba := dot_quantized(&qb, &qa, .checked_i64)!
	assert r_ab.raw_accum == 3 && r_ba.raw_accum == 3
	assert math.f64_bits(r_ab.value) == math.f64_bits(r_ba.value)
	assert math.is_finite(r_ab.value) && r_ab.value == math.max_f64

	// 2. .mse_grid and CalibrationReport must preserve scale equivariance and non-zero RMSE/SQNR
	// at tiny magnitudes (2^-600) where unnormalized squared residuals underflow to 0.0.
	p600 := math.ldexp(1.0, -600)
	tiny_s := [0.5 * p600, 1.0 * p600]
	unit_s := [0.5, 1.0]
	defer {
		unsafe {
			tiny_s.free()
			unit_s.free()
		}
	}
	sc_unit, rep_unit := calibrate_f64(unit_s, CalibrationConfig{
		method:     .mse_grid
		scheme:     sch
		min_scale:  1e-20
		grid_steps: 257
	})!
	sc_tiny, rep_tiny := calibrate_f64(tiny_s, CalibrationConfig{
		method:     .mse_grid
		scheme:     sch
		min_scale:  1e-200
		grid_steps: 257
	})!
	assert math.abs(sc_tiny.value() / sc_unit.value() - p600) <= 1e-12 * p600
	assert rep_tiny.rmse > 0.0
	assert math.abs(rep_tiny.rmse / rep_unit.rmse - p600) <= 1e-12 * p600
	assert math.abs(rep_tiny.sqnr_db - rep_unit.sqnr_db) < 1e-9

	// Per-channel calibrate_tensor_f64 report must also preserve non-zero RMSE/SQNR at 2^-600.
	pc_tiny := [0.5 * p600, 1.0 * p600, 0.5 * p600, 1.0 * p600]
	defer {
		unsafe { pc_tiny.free() }
	}
	mut t_pc_tiny := tensor.from_slice[f64](pc_tiny, tensor.shape_2d(2, 2)!, .row_major)!
	defer {
		t_pc_tiny.destroy()
	}
	pc_sch := per_channel_symmetric_i8_scheme(0, .nearest_even, .reject)!
	mut prm_pc_tiny, rep_pc_tiny := calibrate_tensor_f64(t_pc_tiny.as_view()!, CalibrationConfig{
		method:     .mse_grid
		scheme:     pc_sch
		min_scale:  1e-200
		grid_steps: 257
	})!
	defer {
		prm_pc_tiny.destroy()
	}
	assert rep_pc_tiny.rmse > 0.0
	assert math.abs(rep_pc_tiny.rmse / rep_unit.rmse - p600) <= 1e-12 * p600
	assert math.abs(rep_pc_tiny.sqnr_db - rep_unit.sqnr_db) < 1e-9

	// 3. Mixed-magnitude calibration ([127 * 2^490, 2^-100]) must normalize residuals independently
	// of signal magnitude so MSE = 2^-201, RMSE = 2^-100.5, and SQNR ~= 3594.23 dB are exact (not 0 / +Inf).
	mix_s := [127.0 * math.ldexp(1.0, 490), math.ldexp(1.0, -100)]
	defer {
		unsafe { mix_s.free() }
	}
	exp_mse := math.ldexp(1.0, -201)
	exp_rmse := math.sqrt(exp_mse)
	exp_sqnr := 10.0 * (2.0 * math.log10(127.0) + 1180.0 * math.log10(2.0))
	mix_methods := [CalibrationMethod.absmax, .mse_grid, .histogram_mse]
	defer {
		unsafe { mix_methods.free() }
	}
	for m in mix_methods {
		_, rep_mix := calibrate_f64(mix_s, CalibrationConfig{
			method:     m
			scheme:     sch
			min_scale:  1.0
			grid_steps: 16
			num_bins:   32
		})!
		assert math.abs(rep_mix.mse - exp_mse) <= 1e-12 * exp_mse
		assert math.abs(rep_mix.rmse - exp_rmse) <= 1e-12 * exp_rmse
		assert math.is_finite(rep_mix.sqnr_db) && math.abs(rep_mix.sqnr_db - exp_sqnr) < 1e-6
	}
	// Per-channel calibrate_tensor_f64 must also compute exact mixed-magnitude MSE/RMSE/SQNR.
	pc_mix := [127.0 * math.ldexp(1.0, 490), math.ldexp(1.0, -100), 127.0 * math.ldexp(1.0, 490),
		math.ldexp(1.0, -100)]
	defer {
		unsafe { pc_mix.free() }
	}
	mut t_pc_mix := tensor.from_slice[f64](pc_mix, tensor.shape_2d(2, 2)!, .row_major)!
	defer {
		t_pc_mix.destroy()
	}
	mut prm_pc_mix, rep_pc_mix := calibrate_tensor_f64(t_pc_mix.as_view()!, CalibrationConfig{
		method:    .absmax
		scheme:    pc_sch
		min_scale: 1.0
	})!
	defer {
		prm_pc_mix.destroy()
	}
	assert math.abs(rep_pc_mix.mse - exp_mse) <= 1e-12 * exp_mse
	assert math.abs(rep_pc_mix.rmse - exp_rmse) <= 1e-12 * exp_rmse
	assert math.is_finite(rep_pc_mix.sqnr_db) && math.abs(rep_pc_mix.sqnr_db - exp_sqnr) < 1e-6
}

fn assert_sqnr_ordinary_bit_exact(samples []f64, sch QuantScheme) ! {
	sc, rep := calibrate_f64(samples, CalibrationConfig{
		method:    .absmax
		scheme:    sch
		min_scale: 0.001
	})!
	mut mse_acc := numeric.new_accumulator(.reject)!
	mut sig_acc := numeric.new_accumulator(.reject)!
	mut sig_absmax := 0.0
	mut err_absmax := 0.0
	for x in samples {
		q := sc.quantize_scalar(x, .nearest_even, .reject)!
		dq := sc.dequantize_scalar(q)!
		d := dq - x
		if math.abs(x) > sig_absmax {
			sig_absmax = math.abs(x)
		}
		if math.abs(d) > err_absmax {
			err_absmax = math.abs(d)
		}
		mse_acc.add(d * d)!
		sig_acc.add(x * x)!
	}
	mse_sum := mse_acc.sum()!
	sig_sum := sig_acc.sum()!
	direct := 10.0 * math.log10(sig_sum / mse_sum)
	assert math.f64_bits(rep.sqnr_db) == math.f64_bits(direct)
	// Confirm this fixture genuinely discriminates direct ldexp+log10 from log-difference fallback.
	_, sig_exp := math.frexp(sig_absmax)
	_, err_exp := math.frexp(err_absmax)
	mut s_mse_acc := numeric.new_accumulator(.reject)!
	mut s_sig_acc := numeric.new_accumulator(.reject)!
	for x in samples {
		q := sc.quantize_scalar(x, .nearest_even, .reject)!
		dq := sc.dequantize_scalar(q)!
		es := math.ldexp(dq - x, -err_exp)
		xs := math.ldexp(x, -sig_exp)
		s_mse_acc.add(es * es)!
		s_sig_acc.add(xs * xs)!
	}
	log_diff := 10.0 * (math.log10(s_sig_acc.sum()! / s_mse_acc.sum()!) +
		f64(2 * (sig_exp - err_exp)) * math.log10(2.0))
	assert math.f64_bits(direct) != math.f64_bits(log_diff)
}

fn test_calibration_sqnr_ordinary_bit_exact() {
	// Ordinary-range CalibrationReport.sqnr_db must remain bit-identical to 10 * log10(sig_sum / mse_sum).
	sch := symmetric_i8_scheme(.nearest_even, .reject)!
	s1 := [127.0, 103.25]
	s2 := [2.58, -2.25, -0.83, -2.26, -2.78]
	defer {
		unsafe {
			s1.free()
			s2.free()
		}
	}
	assert_sqnr_ordinary_bit_exact(s1, sch)!
	assert_sqnr_ordinary_bit_exact(s2, sch)!
}
