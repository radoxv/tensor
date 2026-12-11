module quantized

import base.errors
import kernels.bits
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
