module quantized

import base.errors
import kernels
import kernels.bits
import kernels.numeric
import kernels.random
import math
import tensor

fn test_law_scale_error_bound_and_fixed_point_roundtrip() {
	mut rng := random.seeded(random.seed_from_u64(0x51a1e001), .pcg32_v1)!
	scales := [0.003, 0.125, 1.0, 3.7]
	zps := [i32(0), -17, 42, 128]
	defer {
		unsafe {
			scales.free()
			zps.free()
		}
	}
	for s_idx in 0 .. scales.len {
		s_val := scales[s_idx]
		// Symmetric i8
		sc_sym := new_scale(s_val, 0, .i8, .symmetric)!
		assert math.is_finite(sc_sym.inv_value()) && sc_sym.inv_value() > 0.0
		for q := sc_sym.qmin(); q <= sc_sym.qmax(); q++ {
			dq := sc_sym.dequantize_scalar(q)!
			rq := sc_sym.quantize_scalar(dq, .nearest_even, .reject)!
			assert rq == q
		}
		// Affine u8
		zp := if zps[s_idx] < 0 { i32(0) } else { zps[s_idx] }
		sc_u8 := new_scale(s_val, zp, .u8, .affine)!
		for q := sc_u8.qmin(); q <= sc_u8.qmax(); q++ {
			dq := sc_u8.dequantize_scalar(q)!
			rq := sc_u8.quantize_scalar(dq, .nearest_even, .reject)!
			assert rq == q
		}
		// Error bound on random unclipped inputs
		lo := (f64(sc_u8.qmin()) - f64(zp)) * s_val
		hi := (f64(sc_u8.qmax()) - f64(zp)) * s_val
		for _ in 0 .. 128 {
			x := rng.uniform_f64(lo, hi)!
			q_even := sc_u8.quantize_scalar(x, .nearest_even, .reject)!
			dq_even := sc_u8.dequantize_scalar(q_even)!
			assert math.abs(dq_even - x) <= 0.5 * s_val + 1e-11
			q_trunc := sc_u8.quantize_scalar(x, .trunc, .reject)!
			dq_trunc := sc_u8.dequantize_scalar(q_trunc)!
			assert math.abs(dq_trunc - x) <= s_val + 1e-11
		}
	}
}

fn test_law_calibration_report_matches_oracle() {
	mut rng := random.seeded(random.seed_from_u64(0xca11b002), .pcg32_v1)!
	n := 97
	mut samples := []f64{len: n}
	defer {
		unsafe { samples.free() }
	}
	for i in 0 .. n {
		samples[i] = rng.uniform_f64(-12.0, 25.0)!
	}
	sch := affine_u8_scheme(.nearest_even, .reject)!
	methods := [CalibrationMethod.absmax, .minmax, .percentile, .mse_grid]
	defer {
		unsafe { methods.free() }
	}
	for m in methods {
		sc, rep := calibrate_f64(samples, CalibrationConfig{
			method:        m
			scheme:        sch
			min_scale:     1e-4
			percentile_lo: 2.0
			percentile_hi: 98.0
			grid_steps:    17
		})!
		assert rep.sample_count == u64(n)
		// Independent oracle verification
		mut max_err := 0.0
		mut mse_sum := 0.0
		for x in samples {
			q := sc.quantize_scalar(x, .nearest_even, .reject)!
			dq := sc.dequantize_scalar(q)!
			ae := math.abs(dq - x)
			if ae > max_err {
				max_err = ae
			}
			mse_sum += ae * ae
		}
		assert math.abs(rep.max_abs_error - max_err) < 1e-12
		assert math.abs(rep.mse - mse_sum / f64(n)) < 1e-12
		assert math.abs(rep.rmse - math.sqrt(rep.mse)) < 1e-12
	}
}

fn assert_single_bit_corruption(raw []u8) {
	mut mutated := []u8{len: raw.len}
	defer {
		unsafe { mutated.free() }
	}
	for i, b in raw {
		mutated[i] = b
	}
	for pos in 0 .. raw.len {
		mutated[pos] ^= 0x01
		if _ := decode_packed(mutated) {
			assert false
		} else {
			code := errors.code_of(err)
			errors.destroy_error(err)
			assert code == err_corrupt_format || code == err_unsupported_format
		}
		mutated[pos] ^= 0x01
	}
}

fn run_law_packed_wire_roundtrip(fmt PackFormat, seed u64) ! {
	mut rng := random.seeded(random.seed_from_u64(seed), .pcg32_v1)!
	n := 13
	mut vals := []f64{len: n}
	defer {
		unsafe { vals.free() }
	}
	for i in 0 .. n {
		vals[i] = rng.uniform_f64(-6.0, 6.0)!
	}
	mut t := tensor.from_slice[f64](vals, tensor.shape_1d(n)!, .row_major)!
	defer {
		t.destroy()
	}
	mut pw := pack_f64(t.as_view()!, PackConfig{
		format:     fmt
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw.destroy()
	}
	enc_len := int(pw.encoded_size_bytes()!)
	mut raw := []u8{len: enc_len}
	defer {
		unsafe { raw.free() }
	}
	written := pw.encode_into(mut raw)!
	assert written == enc_len
	mut rt := decode_packed(raw)!
	defer {
		rt.destroy()
	}
	assert rt.format() == pw.format()
	assert rt.block_size() == pw.block_size()
	assert rt.crc32c() == pw.crc32c()
	for b := u64(0); b < pw.block_count(); b++ {
		assert rt.block_scale(b)! == pw.block_scale(b)!
	}
	assert_single_bit_corruption(raw)
}

fn test_law_packed_wire_roundtrip_q8() {
	run_law_packed_wire_roundtrip(.q8_0_v1, 0x7ac40003)!
}

fn test_law_packed_wire_roundtrip_q4() {
	run_law_packed_wire_roundtrip(.q4_0_v1, 0x7ac40004)!
}

fn test_law_dot_and_gemv_refinement() {
	mut rng := random.seeded(random.seed_from_u64(0x6e370004), .pcg32_v1)!
	m := 5
	k := 11
	mut w_vals := []f64{len: m * k}
	mut x_vals := []f64{len: k}
	defer {
		unsafe {
			w_vals.free()
			x_vals.free()
		}
	}
	for i in 0 .. w_vals.len {
		w_vals[i] = rng.uniform_f64(-3.0, 3.0)!
	}
	for i in 0 .. k {
		x_vals[i] = rng.uniform_f64(-2.0, 2.0)!
	}
	mut tw := tensor.from_slice[f64](w_vals, tensor.shape_2d(m, k)!, .row_major)!
	mut tx := tensor.from_slice[f64](x_vals, tensor.shape_1d(k)!, .row_major)!
	mut tout := tensor.zeros[f64](tensor.shape_1d(m)!, .row_major)!
	defer {
		tw.destroy()
		tx.destroy()
		tout.destroy()
	}
	mut pw := pack_f64(tw.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw.destroy()
	}
	mut omv := tout.as_mut_view()!
	gemv_packed_into_f64(mut omv, &pw, tx.as_view()!, .reject)!

	mut unpacked := pw.unpack_f64()!
	defer {
		unpacked.destroy()
	}
	for r := i64(0); r < i64(m); r++ {
		mut oracle := 0.0
		for c := i64(0); c < i64(k); c++ {
			oracle += unpacked.at_2d(r, c)! * tx.at_1d(c)!
		}
		assert math.abs(tout.at_1d(r)! - oracle) < 1e-12
	}
}

// Independent reference GEMV oracle: explicit f64 unpack + per-row numeric.Accumulator dot product.
fn oracle_gemv_unpacked_f64(pw &PackedWeights, x tensor.TensorView[f64], nan_policy kernels.NanPolicy) ![]f64 {
	m := pw.shape().dim(0)!
	k := pw.shape().dim(1)!
	mut unpacked := pw.unpack_f64()!
	defer {
		unpacked.destroy()
	}
	mut res := []f64{len: int(m)}
	mut ok := false
	defer {
		if !ok {
			unsafe { res.free() }
		}
	}
	for r := i64(0); r < m; r++ {
		mut acc := numeric.new_accumulator(nan_policy)!
		for c := i64(0); c < k; c++ {
			w_val := unpacked.at_2d(r, c)!
			x_val := x.at_1d(c)!
			prod := w_val * x_val
			if nan_policy == .reject && !math.is_finite(prod) {
				return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite product')
			}
			acc.add(prod)!
		}
		res[int(r)] = acc.sum()!
	}
	ok = true
	return res
}

fn verify_gemv_case(m i64, k i64, blk_size u32, fmt PackFormat, seed u64, strided bool) ! {
	mut rng := random.seeded(random.seed_from_u64(seed), .pcg32_v1)!
	n_w := int(m * k)
	mut w_vals := []f64{len: n_w}
	mut x_vals := []f64{len: int(k) * 2 + 1}
	defer {
		unsafe {
			w_vals.free()
			x_vals.free()
		}
	}
	for i in 0 .. n_w {
		w_vals[i] = rng.uniform_f64(-4.0, 4.0)!
	}
	for i in 0 .. x_vals.len {
		x_vals[i] = rng.uniform_f64(-2.5, 2.5)!
	}
	mut tw := tensor.from_slice[f64](w_vals, tensor.shape_2d(m, k)!, .row_major)!
	mut tx_full := tensor.from_slice[f64](x_vals, tensor.shape_1d(x_vals.len)!, .row_major)!
	mut to_full := tensor.full[f64](tensor.shape_1d(m * 2 + 1)!, -77.0, .row_major)!
	defer {
		tw.destroy()
		tx_full.destroy()
		to_full.destroy()
	}
	mut pw := pack_f64(tw.as_view()!, PackConfig{
		format:     fmt
		block_size: blk_size
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw.destroy()
	}
	xv := if strided {
		tx_full.as_view()!.slice_axis(0, 1, 1 + k * 2, 2)!.flip_axis(0)!
	} else {
		tx_full.as_view()!.slice_axis(0, 0, k, 1)!
	}
	mut to_mv := to_full.as_mut_view()!
	mut omv := if strided {
		mut sl := to_mv.slice_axis_mut(0, 1, 1 + m * 2, 2)!
		sl.flip_axis_mut(0)!
	} else {
		to_mv.slice_axis_mut(0, 0, m, 1)!
	}
	gemv_packed_into_f64(mut omv, &pw, xv, .reject)!
	oracle := oracle_gemv_unpacked_f64(&pw, xv, .reject)!
	defer {
		unsafe { oracle.free() }
	}
	for r := i64(0); r < m; r++ {
		got := omv.at_1d(r)!
		assert math.f64_bits(got) == math.f64_bits(oracle[int(r)])
	}
}

fn test_law_gemv_packed_q8_and_q4_differential_oracle() {
	// Odd, non-multiple-of-block_size, aligned 4-row, aligned 4-row + tail, cross-row nibble parity
	verify_gemv_case(1, 1, 2, .q8_0_v1, 0x180001, false)!
	verify_gemv_case(1, 1, 2, .q4_0_v1, 0x180002, false)!
	verify_gemv_case(3, 3, 4, .q8_0_v1, 0x180003, false)!
	verify_gemv_case(3, 3, 4, .q4_0_v1, 0x180004, false)!
	verify_gemv_case(5, 7, 2, .q4_0_v1, 0x180005, false)!
	verify_gemv_case(5, 31, 32, .q8_0_v1, 0x180006, false)!
	verify_gemv_case(5, 31, 32, .q4_0_v1, 0x180007, false)!
	verify_gemv_case(7, 33, 32, .q8_0_v1, 0x180008, false)!
	verify_gemv_case(7, 33, 32, .q4_0_v1, 0x180009, false)!
	verify_gemv_case(9, 129, 32, .q8_0_v1, 0x18000a, false)!
	verify_gemv_case(9, 129, 32, .q4_0_v1, 0x18000b, false)!
	verify_gemv_case(8, 64, 32, .q8_0_v1, 0x18000c, false)!
	verify_gemv_case(8, 64, 32, .q4_0_v1, 0x18000d, false)!
	verify_gemv_case(11, 64, 32, .q8_0_v1, 0x18000e, false)!
	verify_gemv_case(11, 64, 32, .q4_0_v1, 0x18000f, false)!
	// Strided & flipped x and out views
	verify_gemv_case(11, 64, 32, .q4_0_v1, 0x180010, true)!
	verify_gemv_case(7, 33, 32, .q8_0_v1, 0x180011, true)!
	verify_gemv_case(7, 33, 32, .q4_0_v1, 0x180012, true)!
}

fn test_law_gemv_packed_empty_nibble_neg8_compensation_and_propagate() {
	// Empty K = 0 (M = 4): fills out with 0.0
	mut tw_k0 := tensor.zeros[f64](tensor.shape_2d(4, 0)!, .row_major)!
	mut tx_k0 := tensor.zeros[f64](tensor.shape_1d(0)!, .row_major)!
	mut to_k0 := tensor.full[f64](tensor.shape_1d(4)!, 5.0, .row_major)!
	defer {
		tw_k0.destroy()
		tx_k0.destroy()
		to_k0.destroy()
	}
	mut pw_k0 := pack_f64(tw_k0.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_k0.destroy()
	}
	mut omv_k0 := to_k0.as_mut_view()!
	gemv_packed_into_f64(mut omv_k0, &pw_k0, tx_k0.as_view()!, .reject)!
	for r := i64(0); r < 4; r++ {
		assert to_k0.at_1d(r)! == 0.0
	}

	// Empty M = 0 (K = 3): still rejects NaN in x under .reject, succeeds on finite x
	mut tw_m0 := tensor.zeros[f64](tensor.shape_2d(0, 3)!, .row_major)!
	x_nan_v := [1.0, math.nan(), 2.0]
	x_fin_v := [1.0, 2.0, 3.0]
	defer {
		unsafe {
			x_nan_v.free()
			x_fin_v.free()
		}
	}
	mut tx_nan := tensor.from_slice[f64](x_nan_v, tensor.shape_1d(3)!, .row_major)!
	mut tx_fin := tensor.from_slice[f64](x_fin_v, tensor.shape_1d(3)!, .row_major)!
	mut to_m0 := tensor.zeros[f64](tensor.shape_1d(0)!, .row_major)!
	defer {
		tw_m0.destroy()
		tx_nan.destroy()
		tx_fin.destroy()
		to_m0.destroy()
	}
	mut pw_m0 := pack_f64(tw_m0.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_m0.destroy()
	}
	mut omv_m0 := to_m0.as_mut_view()!
	if _ := gemv_packed_into_f64(mut omv_m0, &pw_m0, tx_nan.as_view()!, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	gemv_packed_into_f64(mut omv_m0, &pw_m0, tx_fin.as_view()!, .reject)!

	// Wire-decoded q4_0_v1 with nibble 0x00 (q = -8) across odd K = 3, M = 3
	mut tw_n8 := tensor.full[f64](tensor.shape_2d(3, 3)!, 1.0, .row_major)!
	defer {
		tw_n8.destroy()
	}
	mut pw_base := pack_f64(tw_n8.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_base.destroy()
	}
	enc_len := int(pw_base.encoded_size_bytes()!)
	mut raw := []u8{len: enc_len}
	defer {
		unsafe { raw.free() }
	}
	_ = pw_base.encode_into(mut raw)!
	// Header for rank 2 is 16 + 16 = 32 bytes; block 0 payload bytes at [36, 37] -> set to 0x00 (q = -8)
	raw[36] = 0x00
	raw[37] = 0x00
	crc := bits.crc32c(raw[..raw.len - 4])
	raw[raw.len - 4] = u8(crc & 0xff)
	raw[raw.len - 3] = u8((crc >> 8) & 0xff)
	raw[raw.len - 2] = u8((crc >> 16) & 0xff)
	raw[raw.len - 1] = u8((crc >> 24) & 0xff)
	mut pw_n8 := decode_packed(raw)!
	defer {
		pw_n8.destroy()
	}
	mut to_n8 := tensor.zeros[f64](tensor.shape_1d(3)!, .row_major)!
	defer {
		to_n8.destroy()
	}
	mut omv_n8 := to_n8.as_mut_view()!
	gemv_packed_into_f64(mut omv_n8, &pw_n8, tx_fin.as_view()!, .reject)!
	oracle_n8 := oracle_gemv_unpacked_f64(&pw_n8, tx_fin.as_view()!, .reject)!
	defer {
		unsafe { oracle_n8.free() }
	}
	for r := i64(0); r < 3; r++ {
		assert math.f64_bits(to_n8.at_1d(r)!) == math.f64_bits(oracle_n8[int(r)])
	}

	// Single per-row compensated accumulator across multiple blocks: 1e16 + 1.0 - 1e16 == 1.0
	// Pack [1 x 8] with block_size = 2 where weights are [1, 0, 1, 0, 1, 0, 0, 0] and x = [1e16, 0, 1.0, 0, -1e16, 0, 0, 0]
	w_comp := [1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0]
	x_comp := [1e16, 0.0, 1.0, 0.0, -1e16, 0.0, 0.0, 0.0]
	defer {
		unsafe {
			w_comp.free()
			x_comp.free()
		}
	}
	mut tw_c := tensor.from_slice[f64](w_comp, tensor.shape_2d(1, 8)!, .row_major)!
	mut tx_c := tensor.from_slice[f64](x_comp, tensor.shape_1d(8)!, .row_major)!
	mut to_c := tensor.zeros[f64](tensor.shape_1d(1)!, .row_major)!
	defer {
		tw_c.destroy()
		tx_c.destroy()
		to_c.destroy()
	}
	mut pw_c := pack_f64(tw_c.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_c.destroy()
	}
	mut omv_c := to_c.as_mut_view()!
	gemv_packed_into_f64(mut omv_c, &pw_c, tx_c.as_view()!, .reject)!
	oracle_c := oracle_gemv_unpacked_f64(&pw_c, tx_c.as_view()!, .reject)!
	defer {
		unsafe { oracle_c.free() }
	}
	assert math.f64_bits(to_c.at_1d(0)!) == math.f64_bits(oracle_c[0])
	assert math.abs(to_c.at_1d(0)! - 1.0) < 1e-6

	// .propagate parity with distinct outcomes: +Inf, -Inf, explicit NaN, 0*Inf->NaN, +Inf+-Inf->NaN, -0.0
	// 6 rows x 3 cols:
	// row 0: [1, 1, 0] @ [+Inf, 1.0, 0.0] -> +Inf
	// row 1: [-1, -1, 0] @ [+Inf, 1.0, 0.0] -> -Inf
	// row 2: [1, 0, 0] @ [+Inf, 1.0, 0.0] + x with explicit NaN tested below
	// row 3: [0, 1, 0] @ [+Inf, 1.0, 0.0] -> 0 * +Inf = NaN
	// row 4: [1, -1, 0] @ [+Inf, +Inf, 0.0] -> +Inf + -Inf = NaN
	// row 5: [-1, 0, 0] @ [0.0, 0.0, 0.0] -> -0.0
	w_prop := [
		1.0,
		1.0,
		1.0,
		-1.0,
		-1.0,
		-1.0,
		0.0,
		1.0,
		1.0,
		1.0,
		0.0,
		-1.0,
		1.0,
		0.0,
		0.0,
	]
	x_prop := [math.inf(1), 1.0, math.inf(1)]
	x_prop_nan := [1.0, math.nan(), -0.0]
	x_prop_neg0 := [-0.0, 0.0, 0.0]
	defer {
		unsafe {
			w_prop.free()
			x_prop.free()
			x_prop_nan.free()
			x_prop_neg0.free()
		}
	}
	mut tw_p := tensor.from_slice[f64](w_prop, tensor.shape_2d(5, 3)!, .row_major)!
	mut tx_p := tensor.from_slice[f64](x_prop, tensor.shape_1d(3)!, .row_major)!
	mut tx_p_nan := tensor.from_slice[f64](x_prop_nan, tensor.shape_1d(3)!, .row_major)!
	mut tx_p_n0 := tensor.from_slice[f64](x_prop_neg0, tensor.shape_1d(3)!, .row_major)!
	mut to_p8 := tensor.zeros[f64](tensor.shape_1d(5)!, .row_major)!
	mut to_p4 := tensor.zeros[f64](tensor.shape_1d(5)!, .row_major)!
	defer {
		tw_p.destroy()
		tx_p.destroy()
		tx_p_nan.destroy()
		tx_p_n0.destroy()
		to_p8.destroy()
		to_p4.destroy()
	}
	mut pw_p8 := pack_f64(tw_p.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	mut pw_p4 := pack_f64(tw_p.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_p8.destroy()
		pw_p4.destroy()
	}
	mut omv_p8 := to_p8.as_mut_view()!
	mut omv_p4 := to_p4.as_mut_view()!
	gemv_packed_into_f64(mut omv_p8, &pw_p8, tx_p.as_view()!, .propagate)!
	gemv_packed_into_f64(mut omv_p4, &pw_p4, tx_p.as_view()!, .propagate)!
	op8 := oracle_gemv_unpacked_f64(&pw_p8, tx_p.as_view()!, .propagate)!
	op4 := oracle_gemv_unpacked_f64(&pw_p4, tx_p.as_view()!, .propagate)!
	defer {
		unsafe {
			op8.free()
			op4.free()
		}
	}
	// Verify distinct non-finite categories: row 0 = +Inf, row 1 = -Inf, row 2 = NaN (0*Inf), row 3 = NaN (+Inf+-Inf)
	assert math.is_inf(to_p8.at_1d(0)!, 1) && math.is_inf(to_p4.at_1d(0)!, 1)
	assert math.is_inf(to_p8.at_1d(1)!, -1) && math.is_inf(to_p4.at_1d(1)!, -1)
	assert math.is_nan(to_p8.at_1d(2)!) && math.is_nan(to_p4.at_1d(2)!)
	assert math.is_nan(to_p8.at_1d(3)!) && math.is_nan(to_p4.at_1d(3)!)
	for r := i64(0); r < 5; r++ {
		if math.is_nan(op8[int(r)]) {
			assert math.is_nan(to_p8.at_1d(r)!)
		} else {
			assert math.f64_bits(to_p8.at_1d(r)!) == math.f64_bits(op8[int(r)])
		}
		if math.is_nan(op4[int(r)]) {
			assert math.is_nan(to_p4.at_1d(r)!)
		} else {
			assert math.f64_bits(to_p4.at_1d(r)!) == math.f64_bits(op4[int(r)])
		}
	}
	// Explicit NaN input under .propagate
	gemv_packed_into_f64(mut omv_p8, &pw_p8, tx_p_nan.as_view()!, .propagate)!
	gemv_packed_into_f64(mut omv_p4, &pw_p4, tx_p_nan.as_view()!, .propagate)!
	assert math.is_nan(to_p8.at_1d(0)!) && math.is_nan(to_p4.at_1d(0)!)
	// Signed zero parity under .propagate
	gemv_packed_into_f64(mut omv_p8, &pw_p8, tx_p_n0.as_view()!, .propagate)!
	gemv_packed_into_f64(mut omv_p4, &pw_p4, tx_p_n0.as_view()!, .propagate)!
	op8_n0 := oracle_gemv_unpacked_f64(&pw_p8, tx_p_n0.as_view()!, .propagate)!
	op4_n0 := oracle_gemv_unpacked_f64(&pw_p4, tx_p_n0.as_view()!, .propagate)!
	defer {
		unsafe {
			op8_n0.free()
			op4_n0.free()
		}
	}
	for r := i64(0); r < 5; r++ {
		assert math.f64_bits(to_p8.at_1d(r)!) == math.f64_bits(op8_n0[int(r)])
		assert math.f64_bits(to_p4.at_1d(r)!) == math.f64_bits(op4_n0[int(r)])
	}
}

fn test_law_gemv_packed_mul_order_fallback_wide_and_overflow_atomic() {
	// Order (q * scale) * x stays finite when scale is small (1e-35) and x is 1e308,
	// whereas computing (q * x) * scale overflows q * x to Inf for both Q8 (127 * 1e308) and Q4 (7 * 1e308).
	assert !math.is_finite(127.0 * 1e308)
	assert !math.is_finite(7.0 * 1e308)
	mut w_small := []f64{len: 8 * 8, init: 1e-33}
	mut x_huge := []f64{len: 8, init: 1e308}
	defer {
		unsafe {
			w_small.free()
			x_huge.free()
		}
	}
	mut tw_s := tensor.from_slice[f64](w_small, tensor.shape_2d(8, 8)!, .row_major)!
	mut tx_h := tensor.from_slice[f64](x_huge, tensor.shape_1d(8)!, .row_major)!
	mut to_s8 := tensor.zeros[f64](tensor.shape_1d(8)!, .row_major)!
	mut to_s4 := tensor.zeros[f64](tensor.shape_1d(8)!, .row_major)!
	defer {
		tw_s.destroy()
		tx_h.destroy()
		to_s8.destroy()
		to_s4.destroy()
	}
	mut pw_s8 := pack_f64(tw_s.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  1e-36
	})!
	mut pw_s4 := pack_f64(tw_s.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  1e-36
	})!
	defer {
		pw_s8.destroy()
		pw_s4.destroy()
	}
	mut omv_s8 := to_s8.as_mut_view()!
	mut omv_s4 := to_s4.as_mut_view()!
	gemv_packed_into_f64(mut omv_s8, &pw_s8, tx_h.as_view()!, .reject)!
	gemv_packed_into_f64(mut omv_s4, &pw_s4, tx_h.as_view()!, .reject)!
	os8 := oracle_gemv_unpacked_f64(&pw_s8, tx_h.as_view()!, .reject)!
	os4 := oracle_gemv_unpacked_f64(&pw_s4, tx_h.as_view()!, .reject)!
	defer {
		unsafe {
			os8.free()
			os4.free()
		}
	}
	for r := i64(0); r < 8; r++ {
		assert math.is_finite(to_s8.at_1d(r)!)
		assert math.f64_bits(to_s8.at_1d(r)!) == math.f64_bits(os8[int(r)])
		assert math.is_finite(to_s4.at_1d(r)!)
		assert math.f64_bits(to_s4.at_1d(r)!) == math.f64_bits(os4[int(r)])
	}

	// Successful finite fallback on 4-row aligned (1 of 4 rows triggers >1e300 certificate with cancellation)
	// AND mid-row transition across blocks (block 0 certified, block 1 uncertified, block 2 certified)
	mut w_fb := []f64{len: 4 * 12, init: 1.0}
	// Row 2 has large magnitude in block 1 (cols 4..7) that exceeds 1e300 certificate with x=1e270, but cancels to 0!
	w_fb[2 * 12 + 4] = 1e35
	w_fb[2 * 12 + 5] = -1e35
	w_fb[2 * 12 + 6] = 1e35
	w_fb[2 * 12 + 7] = -1e35
	mut x_fb := []f64{len: 12, init: 1e270}
	x_fb[0] = 1.0
	x_fb[1] = -1.0
	x_fb[8] = 2.0
	x_fb[9] = -1.0
	defer {
		unsafe {
			w_fb.free()
			x_fb.free()
		}
	}
	mut tw_fb := tensor.from_slice[f64](w_fb, tensor.shape_2d(4, 12)!, .row_major)!
	mut tx_fb := tensor.from_slice[f64](x_fb, tensor.shape_1d(12)!, .row_major)!
	mut to_fb8 := tensor.zeros[f64](tensor.shape_1d(4)!, .row_major)!
	mut to_fb4 := tensor.zeros[f64](tensor.shape_1d(4)!, .row_major)!
	defer {
		tw_fb.destroy()
		tx_fb.destroy()
		to_fb8.destroy()
		to_fb4.destroy()
	}
	mut pw_fb8 := pack_f64(tw_fb.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	mut pw_fb4 := pack_f64(tw_fb.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_fb8.destroy()
		pw_fb4.destroy()
	}
	mut omv_fb8 := to_fb8.as_mut_view()!
	mut omv_fb4 := to_fb4.as_mut_view()!
	gemv_packed_into_f64(mut omv_fb8, &pw_fb8, tx_fb.as_view()!, .reject)!
	gemv_packed_into_f64(mut omv_fb4, &pw_fb4, tx_fb.as_view()!, .reject)!
	ofb8 := oracle_gemv_unpacked_f64(&pw_fb8, tx_fb.as_view()!, .reject)!
	ofb4 := oracle_gemv_unpacked_f64(&pw_fb4, tx_fb.as_view()!, .reject)!
	defer {
		unsafe {
			ofb8.free()
			ofb4.free()
		}
	}
	for r := i64(0); r < 4; r++ {
		assert math.is_finite(to_fb8.at_1d(r)!)
		assert math.f64_bits(to_fb8.at_1d(r)!) == math.f64_bits(ofb8[int(r)])
		assert math.is_finite(to_fb4.at_1d(r)!)
		assert math.f64_bits(to_fb4.at_1d(r)!) == math.f64_bits(ofb4[int(r)])
	}

	// Unaligned odd-K successful finite fallback (M=3, K=9, blk=4)
	mut w_fbo := []f64{len: 3 * 9, init: 1.0}
	w_fbo[1 * 9 + 0] = 1e35
	w_fbo[1 * 9 + 1] = -1e35
	w_fbo[1 * 9 + 2] = 1e35
	w_fbo[1 * 9 + 3] = -1e35
	mut x_fbo := []f64{len: 9, init: 1e270}
	defer {
		unsafe {
			w_fbo.free()
			x_fbo.free()
		}
	}
	mut tw_fbo := tensor.from_slice[f64](w_fbo, tensor.shape_2d(3, 9)!, .row_major)!
	mut tx_fbo := tensor.from_slice[f64](x_fbo, tensor.shape_1d(9)!, .row_major)!
	mut to_fbo8 := tensor.zeros[f64](tensor.shape_1d(3)!, .row_major)!
	mut to_fbo4 := tensor.zeros[f64](tensor.shape_1d(3)!, .row_major)!
	defer {
		tw_fbo.destroy()
		tx_fbo.destroy()
		to_fbo8.destroy()
		to_fbo4.destroy()
	}
	mut pw_fbo8 := pack_f64(tw_fbo.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	mut pw_fbo4 := pack_f64(tw_fbo.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_fbo8.destroy()
		pw_fbo4.destroy()
	}
	mut omv_fbo8 := to_fbo8.as_mut_view()!
	mut omv_fbo4 := to_fbo4.as_mut_view()!
	gemv_packed_into_f64(mut omv_fbo8, &pw_fbo8, tx_fbo.as_view()!, .reject)!
	gemv_packed_into_f64(mut omv_fbo4, &pw_fbo4, tx_fbo.as_view()!, .reject)!
	ofbo8 := oracle_gemv_unpacked_f64(&pw_fbo8, tx_fbo.as_view()!, .reject)!
	ofbo4 := oracle_gemv_unpacked_f64(&pw_fbo4, tx_fbo.as_view()!, .reject)!
	defer {
		unsafe {
			ofbo8.free()
			ofbo4.free()
		}
	}
	for r := i64(0); r < 3; r++ {
		assert math.is_finite(to_fbo8.at_1d(r)!)
		assert math.f64_bits(to_fbo8.at_1d(r)!) == math.f64_bits(ofbo8[int(r)])
		assert math.is_finite(to_fbo4.at_1d(r)!)
		assert math.f64_bits(to_fbo4.at_1d(r)!) == math.f64_bits(ofbo4[int(r)])
	}

	// Wide non-contiguous (broadcast) input exceeding gemv_x_scratch_max_elems (B1 regression test):
	// [1 x 1_048_577] q4_0_v1 with 8-byte broadcast x succeeds via at_1d fallback without O(K) allocation!
	wide_k := gemv_x_scratch_max_elems + 1
	wide_blk := u32(4096)
	wide_bcount := pack_block_count(u64(wide_k), wide_blk)
	wide_bbytes := pack_block_byte_size(.q4_0_v1, wide_blk)
	wide_hdr := pack_header_bytes(2)
	wide_pay := wide_bcount * wide_bbytes
	mut wide_wire := []u8{len: int(wide_hdr + wide_pay + u64(4))}
	defer {
		unsafe { wide_wire.free() }
	}
	wide_wire[0] = pack_magic[0]
	wide_wire[1] = pack_magic[1]
	wide_wire[2] = pack_magic[2]
	wide_wire[3] = pack_magic[3]
	write_u16_le(mut wide_wire, 4, pack_format_version)
	write_u16_le(mut wide_wire, 6, u16(2))
	write_u32_le(mut wide_wire, 8, wide_blk)
	write_u32_le(mut wide_wire, 12, u32(2))
	write_u64_le(mut wide_wire, 16, u64(1))
	write_u64_le(mut wide_wire, 24, u64(wide_k))
	for b := u64(0); b < wide_bcount; b++ {
		bo := int(wide_hdr + b * wide_bbytes)
		// f32(1.0) = 0x3f800000
		write_u32_le(mut wide_wire, bo, u32(0x3f800000))
		for j in 0 .. int(wide_blk / 2) {
			wide_wire[bo + 4 + j] = u8(0x88) // both nibbles == 8 (q == 0)
		}
	}
	// Put q = +1 (nibble 9) at element 0 (low nibble of block 0 byte 0) and at last element (wide_k - 1 = block 256 lane 0)
	wide_wire[int(wide_hdr) + 4] = u8(0x89)
	last_bo := int(wide_hdr + (wide_bcount - u64(1)) * wide_bbytes)
	wide_wire[last_bo + 4] = u8(0x89)
	wide_crc := bits.crc32c(wide_wire[..wide_wire.len - 4])
	write_u32_le(mut wide_wire, wide_wire.len - 4, wide_crc)
	mut pw_wide := decode_packed(wide_wire)!
	defer {
		pw_wide.destroy()
	}
	sc_x_val := [2.5]
	sc_nan_val := [math.nan()]
	defer {
		unsafe {
			sc_x_val.free()
			sc_nan_val.free()
		}
	}
	mut tx_w_base := tensor.from_slice[f64](sc_x_val, tensor.shape_1d(1)!, .row_major)!
	mut tx_w_nan_base := tensor.from_slice[f64](sc_nan_val, tensor.shape_1d(1)!, .row_major)!
	mut to_wide := tensor.full[f64](tensor.shape_1d(1)!, 9.0, .row_major)!
	defer {
		tx_w_base.destroy()
		tx_w_nan_base.destroy()
		to_wide.destroy()
	}
	xv_wide := tx_w_base.as_view()!.broadcast_to(tensor.shape_1d(wide_k)!)!
	xv_wide_nan := tx_w_nan_base.as_view()!.broadcast_to(tensor.shape_1d(wide_k)!)!
	mut omv_wide := to_wide.as_mut_view()!
	// NaN in wide broadcast x must fail with err_nan_or_inf (not err_limit_exceeded), leaving out unchanged
	if _ := gemv_packed_into_f64(mut omv_wide, &pw_wide, xv_wide_nan, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	assert to_wide.at_1d(0)! == 9.0
	// Finite wide broadcast x succeeds with exact sum 2.5 + 2.5 = 5.0
	gemv_packed_into_f64(mut omv_wide, &pw_wide, xv_wide, .reject)!
	assert to_wide.at_1d(0)! == 5.0
	// Also exercise gemv_q8_row_at_1d and gemv_q4_row_at_1d directly on odd cross-row blocks
	w_at1d_mv := pw_fbo8.buf.as_view()!
	w_at1d_ptr := unsafe { &u8(w_at1d_mv.raw_ptr()) }
	q8_at1d := gemv_q8_row_at_1d(w_at1d_ptr, tx_fbo.as_view()!, u64(9), 9, 4, pack_block_byte_size(.q8_0_v1,
		4), .reject)!
	assert math.f64_bits(q8_at1d) == math.f64_bits(ofbo8[1])

	// Mid-row |s| > 1e304 threshold crossing (blocks 0..2 certified -> block 3 switches to fallback and cancels)
	cross_k := i64(16384)
	mut w_cr := []f64{len: int(cross_k), init: 1e34}
	mut x_cr := []f64{len: int(cross_k), init: 9e265}
	for i in 12288 .. int(cross_k) {
		x_cr[i] = -9e265
	}
	defer {
		unsafe {
			w_cr.free()
			x_cr.free()
		}
	}
	mut tw_cr := tensor.from_slice[f64](w_cr, tensor.shape_2d(1, cross_k)!, .row_major)!
	mut tx_cr := tensor.from_slice[f64](x_cr, tensor.shape_1d(cross_k)!, .row_major)!
	mut to_cr := tensor.zeros[f64](tensor.shape_1d(1)!, .row_major)!
	defer {
		tw_cr.destroy()
		tx_cr.destroy()
		to_cr.destroy()
	}
	mut pw_cr := pack_f64(tw_cr.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 4096
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_cr.destroy()
	}
	mut omv_cr := to_cr.as_mut_view()!
	gemv_packed_into_f64(mut omv_cr, &pw_cr, tx_cr.as_view()!, .reject)!
	ocr := oracle_gemv_unpacked_f64(&pw_cr, tx_cr.as_view()!, .reject)!
	defer {
		unsafe { ocr.free() }
	}
	assert math.is_finite(to_cr.at_1d(0)!)
	assert math.f64_bits(to_cr.at_1d(0)!) == math.f64_bits(ocr[0])

	// Late-row overflow on LAST row in both 4-row aligned (M=8, K=8, blk=4) and odd unaligned (M=5, K=9, blk=4)
	// plus flipped strided x error cleanup (both late-NaN in x and late-row overflow)
	mut w_ov_al := []f64{len: 8 * 8, init: 1.0}
	for c in 0 .. 8 {
		w_ov_al[7 * 8 + c] = 1e38
	}
	mut x_ov_al := []f64{len: 8, init: 1e280}
	mut x_ov_nan := []f64{len: 8, init: 1.0}
	x_ov_nan[0] = math.nan() // after flip_axis(0), this is the LAST element!
	defer {
		unsafe {
			w_ov_al.free()
			x_ov_al.free()
			x_ov_nan.free()
		}
	}
	mut tw_oa := tensor.from_slice[f64](w_ov_al, tensor.shape_2d(8, 8)!, .row_major)!
	mut tx_oa := tensor.from_slice[f64](x_ov_al, tensor.shape_1d(8)!, .row_major)!
	mut tx_on := tensor.from_slice[f64](x_ov_nan, tensor.shape_1d(8)!, .row_major)!
	mut to_oa := tensor.full[f64](tensor.shape_1d(8)!, 9.0, .row_major)!
	defer {
		tw_oa.destroy()
		tx_oa.destroy()
		tx_on.destroy()
		to_oa.destroy()
	}
	mut pw_oa8 := pack_f64(tw_oa.as_view()!, PackConfig{
		format:     .q8_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	mut pw_oa4 := pack_f64(tw_oa.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_oa8.destroy()
		pw_oa4.destroy()
	}
	mut omv_oa := to_oa.as_mut_view()!
	if _ := gemv_packed_into_f64(mut omv_oa, &pw_oa8, tx_oa.as_view()!, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for r := i64(0); r < 8; r++ {
		assert to_oa.at_1d(r)! == 9.0
	}
	if _ := gemv_packed_into_f64(mut omv_oa, &pw_oa4, tx_oa.as_view()!, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for r := i64(0); r < 8; r++ {
		assert to_oa.at_1d(r)! == 9.0
	}
	// Flipped strided x with late NaN (exercises x_scratch cleanup on error)
	if _ := gemv_packed_into_f64(mut omv_oa, &pw_oa8, tx_on.as_view()!.flip_axis(0)!, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for r := i64(0); r < 8; r++ {
		assert to_oa.at_1d(r)! == 9.0
	}
	// Flipped finite strided x followed by late-row overflow (exercises both x_scratch and scratch cleanup)
	if _ := gemv_packed_into_f64(mut omv_oa, &pw_oa4, tx_oa.as_view()!.flip_axis(0)!, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for r := i64(0); r < 8; r++ {
		assert to_oa.at_1d(r)! == 9.0
	}

	// Odd unaligned late-row sum overflow (M=5, K=9, blk=4)
	mut w_ov_od := []f64{len: 5 * 9, init: 1.0}
	for c in 0 .. 9 {
		w_ov_od[4 * 9 + c] = 1e38
	}
	mut x_ov_od := []f64{len: 9, init: 1e270}
	defer {
		unsafe {
			w_ov_od.free()
			x_ov_od.free()
		}
	}
	mut tw_od := tensor.from_slice[f64](w_ov_od, tensor.shape_2d(5, 9)!, .row_major)!
	mut tx_od := tensor.from_slice[f64](x_ov_od, tensor.shape_1d(9)!, .row_major)!
	mut to_od := tensor.full[f64](tensor.shape_1d(5)!, 9.0, .row_major)!
	defer {
		tw_od.destroy()
		tx_od.destroy()
		to_od.destroy()
	}
	mut pw_od4 := pack_f64(tw_od.as_view()!, PackConfig{
		format:     .q4_0_v1
		block_size: 4
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw_od4.destroy()
	}
	mut omv_od := to_od.as_mut_view()!
	if _ := gemv_packed_into_f64(mut omv_od, &pw_od4, tx_od.as_view()!, .reject) {
		assert false
	} else {
		assert errors.code_of(err) == err_nan_or_inf
		errors.destroy_error(err)
	}
	for r := i64(0); r < 5; r++ {
		assert to_od.at_1d(r)! == 9.0
	}
}
