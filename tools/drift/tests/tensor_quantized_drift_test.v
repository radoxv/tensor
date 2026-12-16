module main

import base.errors
import drift_v
import math
import tensor
import tensor.quantized
import x.json2

fn decode_f64_samples_q(any_val json2.Any) ![]f64 {
	arr := any_val as []json2.Any
	mut out := []f64{cap: arr.len}
	for item in arr {
		match item {
			f64 { out << item }
			i64 { out << f64(item) }
			int { out << f64(item) }
			else { return error('sample item is not numeric') }
		}
	}
	return out
}

fn fmt_i32_csv(vals []i32) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		parts << '${v}'
	}
	return parts.join(',')
}

fn fmt_f64_q(vals []f64) string {
	mut parts := []string{cap: vals.len}
	defer {
		unsafe { parts.free() }
	}
	for v in vals {
		if v == math.trunc(v) && math.abs(v) < 9e15 {
			parts << '${i64(v)}'
		} else {
			parts << '${v}'
		}
	}
	return parts.join(',')
}

fn err_code_str(err IError) string {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return '${c}'
}

fn run_tensor_quantized_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut float_out := 0.0
	mut float_sec := 0.0
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut observed_writes := []string{}
	mut check_frame_needed := true
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if frame_before != 'empty' {
				frame_before.free()
			}
			if frame_after != 'empty' {
				frame_after.free()
			}
		}
	}

	match op {
		'scale_validation' {
			c_zero := if _ := quantized.new_scale(0.0, 0, .i8, .symmetric) {
				''
			} else {
				err_code_str(err)
			}
			c_neg := if _ := quantized.new_scale(-0.5, 0, .i8, .symmetric) {
				''
			} else {
				err_code_str(err)
			}
			c_nan := if _ := quantized.new_scale(math.nan(), 0, .i8, .symmetric) {
				''
			} else {
				err_code_str(err)
			}
			c_inf := if _ := quantized.new_scale(math.inf(1), 0, .i8, .symmetric) {
				''
			} else {
				err_code_str(err)
			}
			c_denorm := if _ := quantized.new_scale(1e-320, 0, .i8, .symmetric) {
				''
			} else {
				err_code_str(err)
			}
			c_sym_zp := if _ := quantized.new_scale(1.0, 1, .i8, .symmetric) {
				''
			} else {
				err_code_str(err)
			}
			c_u8_zp := if _ := quantized.new_scale(1.0, 256, .u8, .affine) {
				''
			} else {
				err_code_str(err)
			}
			text_out = 'zero=${c_zero}|neg=${c_neg}|nan=${c_nan}|inf=${c_inf}|denorm=${c_denorm}|sym_zp=${c_sym_zp}|u8_zp=${c_u8_zp}'
			unsafe {
				c_zero.free()
				c_neg.free()
				c_nan.free()
				c_inf.free()
				c_denorm.free()
				c_sym_zp.free()
				c_u8_zp.free()
			}
		}
		'unset_and_zero_value' {
			z_sch := quantized.QuantScheme{}
			c_sch := if _ := z_sch.validate() { '' } else { err_code_str(err) }
			c_prop := if _ := quantized.symmetric_i8_scheme(.nearest_even, .propagate) {
				''
			} else {
				err_code_str(err)
			}
			z_sc := quantized.Scale{}
			c_sc := if _ := z_sc.quantize_scalar(1.0, .nearest_even, .reject) {
				''
			} else {
				err_code_str(err)
			}
			z_prm := quantized.QuantParams{}
			c_prm := if _ := z_prm.scale_at(0) { '' } else { err_code_str(err) }
			z_qt := quantized.QuantizedTensor{}
			c_qt := if _ := z_qt.at_raw_i64(0) { '' } else { err_code_str(err) }
			text_out = 'scheme=${c_sch}|propagate=${c_prop}|scale=${c_sc}|params=${c_prm}|qt=${c_qt}'
			unsafe {
				c_sch.free()
				c_prop.free()
				c_sc.free()
				c_prm.free()
				c_qt.free()
			}
		}
		'quantize_rounding_halves' {
			samples := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			sc_val := ctx.when_any(case_id, 'float_input')! as f64
			sc := quantized.new_scale(sc_val, 0, .i8, .symmetric)!
			mut ev := []i32{len: samples.len}
			mut aw := []i32{len: samples.len}
			mut tr := []i32{len: samples.len}
			defer {
				unsafe {
					ev.free()
					aw.free()
					tr.free()
				}
			}
			for i, x in samples {
				ev[i] = sc.quantize_scalar(x, .nearest_even, .reject)!
				aw[i] = sc.quantize_scalar(x, .nearest_away, .reject)!
				tr[i] = sc.quantize_scalar(x, .trunc, .reject)!
			}
			s_ev := fmt_i32_csv(ev)
			s_aw := fmt_i32_csv(aw)
			s_tr := fmt_i32_csv(tr)
			text_out = 'even=${s_ev}|away=${s_aw}|trunc=${s_tr}'
			unsafe {
				s_ev.free()
				s_aw.free()
				s_tr.free()
			}
		}
		'quantize_affine_u8' {
			samples := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			sc := quantized.new_scale(1.0 / 255.0, 0, .u8, .affine)!
			mut qs := []i32{len: samples.len}
			defer {
				unsafe { qs.free() }
			}
			for i, x in samples {
				qs[i] = sc.quantize_scalar(x, .nearest_even, .reject)!
			}
			c_nan := if _ := sc.quantize_scalar(math.nan(), .nearest_even, .reject) {
				''
			} else {
				err_code_str(err)
			}
			c_oob := if _ := sc.dequantize_scalar(256) {
				''
			} else {
				err_code_str(err)
			}
			s_u8 := fmt_i32_csv(qs)
			text_out = 'u8=${s_u8}|nan=${c_nan}|oob_deq=${c_oob}'
			unsafe {
				s_u8.free()
				c_nan.free()
				c_oob.free()
			}
		}
		'quantize_per_channel' {
			samples := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			s0 := quantized.new_scale(0.5, 0, .i8, .symmetric)!
			s1 := quantized.new_scale(1.0, 0, .i8, .symmetric)!
			sc_arr := [s0, s1]
			defer {
				unsafe { sc_arr.free() }
			}
			mut prm := quantized.per_channel_params(0, sc_arr)!
			defer {
				prm.destroy()
			}
			sch := quantized.per_channel_symmetric_i8_scheme(0, .nearest_even, .reject)!
			mut t := tensor.from_slice[f64](samples, tensor.shape_2d(2, 2)!, .row_major)!
			defer {
				t.destroy()
			}
			mut qt := quantized.quantize_f64(t.as_view()!, &prm, sch)!
			defer {
				qt.destroy()
			}
			mut ax0 := []i32{len: 4}
			defer {
				unsafe { ax0.free() }
			}
			for i in 0 .. 4 {
				ax0[i] = i32(qt.at_raw_i64(u64(i))!)
			}
			mut t_bad := tensor.zeros[f64](tensor.shape_2d(3, 2)!, .row_major)!
			defer {
				t_bad.destroy()
			}
			c_ch := if _ := quantized.quantize_f64(t_bad.as_view()!, &prm, sch) {
				''
			} else {
				err_code_str(err)
			}
			sch_u8 := quantized.affine_u8_scheme(.nearest_even, .reject)!
			c_sch := if _ := quantized.quantize_f64(t.as_view()!, &prm, sch_u8) {
				''
			} else {
				err_code_str(err)
			}
			s_ax0 := fmt_i32_csv(ax0)
			text_out = 'ax0=${s_ax0}|ch_mismatch=${c_ch}|scheme_mismatch=${c_sch}'
			unsafe {
				s_ax0.free()
				c_ch.free()
				c_sch.free()
			}
		}
		'dequantize_mismatch_atomic' {
			sc := quantized.new_scale(0.5, 0, .i8, .symmetric)!
			mut prm := quantized.per_tensor_params(sc)!
			defer {
				prm.destroy()
			}
			sch := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			raw_i8 := [i8(1), 2, 3, 4]
			defer {
				unsafe { raw_i8.free() }
			}
			mut qt := quantized.from_raw_i8(raw_i8, tensor.shape_2d(2, 2)!, &prm, sch)!
			defer {
				qt.destroy()
			}
			mut dst := tensor.full[f64](tensor.shape_1d(4)!, 9.0, .row_major)!
			defer {
				dst.destroy()
			}
			b_arr := [dst.at_1d(0)!, dst.at_1d(1)!, dst.at_1d(2)!, dst.at_1d(3)!]
			defer {
				unsafe { b_arr.free() }
			}
			frame_before = fmt_f64_q(b_arr)
			mut mv := dst.as_mut_view()!
			if _ := qt.dequantize_into_f64(mut mv) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			a_arr := [dst.at_1d(0)!, dst.at_1d(1)!, dst.at_1d(2)!, dst.at_1d(3)!]
			defer {
				unsafe { a_arr.free() }
			}
			frame_after = fmt_f64_q(a_arr)
			text_out = frame_after.clone()
		}
		'calibration_absmax_minmax' {
			samples_a := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			samples_b := decode_f64_samples_q(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					samples_a.free()
					samples_b.free()
				}
			}
			sch_sym := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			sc_abs, rep_abs := quantized.calibrate_f64(samples_a, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_sym
				min_scale: 0.001
			})!
			sch_u8 := quantized.affine_u8_scheme(.nearest_even, .reject)!
			sc_const, rep_const := quantized.calibrate_f64(samples_b, quantized.CalibrationConfig{
				method:    .minmax
				scheme:    sch_u8
				min_scale: 0.001
			})!
			float_out = sc_abs.value()
			assert math.abs(rep_abs.max_abs_error - 0.5 * sc_abs.value()) < 1e-12
			float_sec = 0.5 * sc_abs.value()
			int_out = i64(sc_abs.zero_point())
			err_str := if rep_const.max_abs_error == 0.0 {
				'0'
			} else {
				'${rep_const.max_abs_error}'
			}
			text_out = 'const_zp=${sc_const.zero_point()}|const_err=${err_str}'
		}
		'calibration_percentile' {
			samples := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			sch_sym := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			sc_pct, rep_pct := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:        .percentile
				scheme:        sch_sym
				min_scale:     0.001
				percentile_lo: 0.0
				percentile_hi: 80.0
			})!
			int_out = i64(rep_pct.clipped_count)
			bool_out = sc_pct.value() < 100.0 / 127.0
		}
		'calibration_mse_and_errors' {
			samples := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			sch_sym := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			_, rep_abs := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_sym
				min_scale: 0.001
			})!
			_, rep_mse := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:     .mse_grid
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 17
			})!
			bool_out = rep_mse.mse <= rep_abs.mse
			empty_arr := []f64{}
			c_empty := if _, _ := quantized.calibrate_f64(empty_arr, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_sym
				min_scale: 0.001
			})
			{
				''
			} else {
				err_code_str(err)
			}
			c_pct := if _, _ := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:        .percentile
				scheme:        sch_sym
				min_scale:     0.001
				percentile_lo: 90.0
				percentile_hi: 10.0
			})
			{
				''
			} else {
				err_code_str(err)
			}
			c_grid := if _, _ := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:     .mse_grid
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 1
			})
			{
				''
			} else {
				err_code_str(err)
			}
			text_out = 'empty=${c_empty}|bad_pct=${c_pct}|bad_grid=${c_grid}'
			unsafe {
				c_empty.free()
				c_pct.free()
				c_grid.free()
			}
		}
		'calibration_all_zero' {
			samples := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			min_sc := ctx.when_any(case_id, 'float_input')! as f64
			sch_sym := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			sc_z, rep_z := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_sym
				min_scale: min_sc
			})!
			float_out = sc_z.value()
			float_sec = rep_z.sqnr_db
			c_floor := if _, _ := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_sym
				min_scale: 0.0
			})
			{
				''
			} else {
				err_code_str(err)
			}
			text_out = 'zero_floor_err=${c_floor}'
			unsafe { c_floor.free() }
		}
		'calibration_histogram_mse_kl' {
			samples := decode_f64_samples_q(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			sch_sym := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			sch_u8 := quantized.affine_u8_scheme(.nearest_even, .reject)!
			_, rep_abs := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_sym
				min_scale: 0.001
			})!
			_, rep_hm := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 32
				num_bins:   64
			})!
			s_tie := [253.0, 254.0]
			s_win := [253.0, 253.0, 254.0]
			defer {
				unsafe {
					s_tie.free()
					s_win.free()
				}
			}
			sc_tie, _ := quantized.calibrate_f64(s_tie, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 128
				num_bins:   256
			})!
			sc_win, _ := quantized.calibrate_f64(s_win, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 128
				num_bins:   256
			})!
			bool_out = rep_hm.mse <= rep_abs.mse && sc_win.value() < sc_tie.value()

			// Deterministic non-uniform peaked body in [-3, 3] + 1 extreme outlier at 20.0 -> KL clips outlier
			mut kl_s := []f64{len: 1025}
			defer {
				unsafe { kl_s.free() }
			}
			for i in 0 .. 1024 {
				u := -1.0 + 2.0 * f64(i) / 1023.0
				kl_s[i] = 3.0 * u * u * u
			}
			kl_s[1024] = 20.0
			sc_kl_abs, _ := quantized.calibrate_f64(kl_s, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_sym
				min_scale: 0.001
			})!
			sc_kl, rep_kl := quantized.calibrate_f64(kl_s, quantized.CalibrationConfig{
				method:     .histogram_kl
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 128
				num_bins:   2048
			})!
			bool_sec = sc_kl.is_valid() && math.is_finite(rep_kl.mse)
				&& sc_kl.value() < sc_kl_abs.value() * 0.5

			c_bad_mse := if _, _ := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 16
				num_bins:   15
			})
			{
				''
			} else {
				err_code_str(err)
			}
			c_bad_kl := if _, _ := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:     .histogram_kl
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 16
				num_bins:   128
			})
			{
				''
			} else {
				err_code_str(err)
			}
			c_bad_grid := if _, _ := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 1
				num_bins:   64
			})
			{
				''
			} else {
				err_code_str(err)
			}
			nan_s := [1.0, math.nan(), 2.0]
			c_nan := if _, _ := quantized.calibrate_f64(nan_s, quantized.CalibrationConfig{
				method:     .histogram_kl
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 16
				num_bins:   256
			})
			{
				''
			} else {
				err_code_str(err)
			}
			unsafe { nan_s.free() }
			empty_s := []f64{}
			c_empty := if _, _ := quantized.calibrate_f64(empty_s, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 16
				num_bins:   64
			})
			{
				''
			} else {
				err_code_str(err)
			}
			z_s := [0.0, 0.0, 0.0]
			c_s := [5.0, 5.0, 5.0]
			defer {
				unsafe {
					z_s.free()
					c_s.free()
				}
			}
			sc_z, _ := quantized.calibrate_f64(z_s, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 16
				num_bins:   64
			})!
			_, rep_c := quantized.calibrate_f64(c_s, quantized.CalibrationConfig{
				method:     .histogram_kl
				scheme:     sch_u8
				min_scale:  0.001
				grid_steps: 16
				num_bins:   256
			})!
			err_c := if rep_c.max_abs_error == 0.0 { '0' } else { '${rep_c.max_abs_error}' }
			tie_i := if math.abs(sc_tie.value() - 2.0) < 1e-12 { 2 } else { 0 }
			text_out = 'bad_mse_bins=${c_bad_mse}|bad_kl_bins=${c_bad_kl}|bad_grid=${c_bad_grid}|nan=${c_nan}|empty=${c_empty}|zero_scale=${sc_z.value()}|const_err=${err_c}|tie=${tie_i}'
			unsafe {
				c_bad_mse.free()
				c_bad_kl.free()
				c_bad_grid.free()
				c_nan.free()
				c_empty.free()
			}
		}
		'calibration_histogram_closed_form' {
			sch_sym := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			sch_trunc := quantized.symmetric_i8_scheme(.trunc, .reject)!
			sch_u8 := quantized.affine_u8_scheme(.nearest_even, .reject)!
			sch_i8_aff := quantized.affine_i8_scheme(.nearest_even, .reject)!

			// 1. Scale equivariance on tiny inputs [253, 253, 254] * 2^-600
			pow_tiny := math.ldexp(1.0, -600)
			tiny_eq := [253.0 * pow_tiny, 253.0 * pow_tiny, 254.0 * pow_tiny]
			// 2. .trunc bin-mean clamping on [-0.09, 0.09, 0.09]
			trunc_s := [-0.09, 0.09, 0.09]
			// 3. Closed-form symmetric KL tie-break [127.5, 256.0] (B=256, G=2)
			kl_tie := [127.5, 256.0]
			// 4. Closed-form signed affine KL window (B=512, G=2)
			kl_aff := [-256.0, -254.5, -254.5, -127.5, 127.5, 254.5, 254.5, 256.0]
			defer {
				unsafe {
					tiny_eq.free()
					trunc_s.free()
					kl_tie.free()
					kl_aff.free()
				}
			}
			sc_teq, _ := quantized.calibrate_f64(tiny_eq, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_sym
				min_scale:  math.ldexp(1.0, -700)
				grid_steps: 128
				num_bins:   256
			})!
			sc_tr, rep_tr := quantized.calibrate_f64(trunc_s, quantized.CalibrationConfig{
				method:     .histogram_mse
				scheme:     sch_trunc
				min_scale:  1e-6
				grid_steps: 32
				num_bins:   64
			})!
			sc_kt, _ := quantized.calibrate_f64(kl_tie, quantized.CalibrationConfig{
				method:     .histogram_kl
				scheme:     sch_sym
				min_scale:  0.001
				grid_steps: 2
				num_bins:   256
			})!
			sc_ku8, rep_ku8 := quantized.calibrate_f64(kl_aff, quantized.CalibrationConfig{
				method:     .histogram_kl
				scheme:     sch_u8
				min_scale:  0.001
				grid_steps: 2
				num_bins:   512
			})!
			sc_ki8, rep_ki8 := quantized.calibrate_f64(kl_aff, quantized.CalibrationConfig{
				method:     .histogram_kl
				scheme:     sch_i8_aff
				min_scale:  0.001
				grid_steps: 2
				num_bins:   512
			})!
			bool_out = math.abs(sc_teq.value() - (253.0 * pow_tiny) / 127.0) < 1e-3 * pow_tiny
				&& math.abs(sc_tr.value() - 0.09 / 127.0) < 1e-15
			bool_sec = math.abs(sc_kt.value() - 256.0 / 127.0) < 1e-12
				&& math.abs(sc_ku8.value() - 1.0) < 1e-12
				&& math.abs(sc_ki8.value() - 1.0) < 1e-12
			tr_err := if rep_tr.max_abs_error == 0.0 { '0' } else { '${rep_tr.max_abs_error}' }
			text_out = 'u8_zp=${sc_ku8.zero_point()}:${rep_ku8.clipped_count}|i8_zp=${sc_ki8.zero_point()}:${rep_ki8.clipped_count}|trunc_err=${tr_err}'
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	if check_frame_needed {
		mut out_frame := map[string]json2.Any{}
		out_frame['before'] = json2.Any(frame_before)
		out_frame['after'] = json2.Any(frame_after)
		mut frame_map := map[string]json2.Any{}
		frame_map['out'] = json2.Any(out_frame)
		frame_json := json2.Any(frame_map).json_str()
		defer {
			unsafe { frame_json.free() }
		}
		ctx.check_frame(case_id, frame_json)!
	}

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
	obs_map['int_output'] = json2.Any(int_out)
	obs_map['float_output'] = json2.Any(float_out)
	obs_map['float_secondary'] = json2.Any(float_sec)
	obs_map['bool_output'] = json2.Any(bool_out)
	obs_map['bool_secondary'] = json2.Any(bool_sec)
	obs_map['text_output'] = json2.Any(text_out)
	obs := json2.Any(obs_map).json_str()
	defer {
		unsafe {
			obs.free()
			if err_code != '' {
				err_code.free()
			}
			if text_out != '' {
				text_out.free()
			}
		}
	}
	ctx.check_projection(case_id, obs)!
	if !ctx.in_mutation {
		payload := json2.decode[json2.Any](obs)!
		ctx.record_observation_with_writes(case_id, payload, observed_writes)
	}
}

fn test_tensor_quantized_contract() ! {
	cases := [
		'scale-positive-finite-and-reciprocal-enforced',
		'quantized-unset-propagate-and-zero-value-fail-closed',
		'quantize-rounding-modes-positive-and-negative-halves',
		'quantize-affine-u8-and-nan-rejected',
		'quantize-per-channel-axis-scaling-and-mismatch',
		'dequantize-into-shape-mismatch-atomic',
		'calibration-absmax-and-constant-affine-exact',
		'calibration-percentile-clips-outliers',
		'calibration-mse-grid-and-invalid-configs',
		'calibration-all-zero-uses-explicit-min-scale',
		'calibration-histogram-mse-and-kl-validation',
		'calibration-histogram-closed-form-oracles',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'tensor-quantized'
		test:     'tools.drift.tests.tensor_quantized_drift_test#test_tensor_quantized_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_tensor_quantized_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
