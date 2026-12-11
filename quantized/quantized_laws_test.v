module quantized

import base.errors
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
