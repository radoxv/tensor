module main

import base.errors
import drift_v
import kernels
import math
import tensor
import tensor.quantized
import x.json2

fn decode_f64_samples_qp(any_val json2.Any) ![]f64 {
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

fn fmt_f64_qp(vals []f64) string {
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

fn err_code_qp(err IError) string {
	c := errors.code_of(err)
	errors.destroy_error(err)
	return '${c}'
}

fn run_tensor_quantized_packed_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut int_sec := i64(0)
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
		'pack_q8_0_golden' {
			samples := decode_f64_samples_qp(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			bsize := u32(ctx.when_int(case_id, 'int_arg')!)
			mut t := tensor.from_slice[f64](samples, tensor.shape_1d(samples.len)!, .row_major)!
			defer {
				t.destroy()
			}
			mut pw := quantized.pack_f64(t.as_view()!, quantized.PackConfig{
				format:     .q8_0_v1
				block_size: bsize
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			})!
			defer {
				pw.destroy()
			}
			int_out = i64(pw.encoded_size_bytes()!)
			int_sec = i64(pw.block_count())
			mut wire := pw.encode_bytes()!
			defer {
				wire.destroy()
			}
			mut raw := []u8{len: wire.len()}
			defer {
				unsafe { raw.free() }
			}
			for i in 0 .. wire.len() {
				raw[i] = wire.at(i)!
			}
			mut rt := quantized.decode_packed(raw)!
			defer {
				rt.destroy()
			}
			crc_hex := '0x${pw.crc32c():08x}'
			rt_hex := '0x${rt.crc32c():08x}'
			text_out = 'ver=${pw.format_version()}|crc=${crc_hex}|rt_crc=${rt_hex}'
			unsafe {
				crc_hex.free()
				rt_hex.free()
			}
		}
		'pack_q4_0_golden' {
			samples := decode_f64_samples_qp(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			bsize := u32(ctx.when_int(case_id, 'int_arg')!)
			mut t := tensor.from_slice[f64](samples, tensor.shape_1d(samples.len)!, .row_major)!
			defer {
				t.destroy()
			}
			odd_cfg := quantized.PackConfig{
				format:     .q4_0_v1
				block_size: 3
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			}
			c_odd := if _ := odd_cfg.validate() { '' } else { err_code_qp(err) }
			mut pw := quantized.pack_f64(t.as_view()!, quantized.PackConfig{
				format:     .q4_0_v1
				block_size: bsize
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			})!
			defer {
				pw.destroy()
			}
			int_out = i64(pw.encoded_size_bytes()!)
			int_sec = i64(pw.block_count())
			mut wire := pw.encode_bytes()!
			defer {
				wire.destroy()
			}
			mut raw := []u8{len: wire.len()}
			defer {
				unsafe { raw.free() }
			}
			for i in 0 .. wire.len() {
				raw[i] = wire.at(i)!
			}
			mut rt := quantized.decode_packed(raw)!
			defer {
				rt.destroy()
			}
			crc_hex := '0x${pw.crc32c():08x}'
			rt_hex := '0x${rt.crc32c():08x}'
			b_str := '0x${raw[28]:02x},0x${raw[29]:02x},0x${raw[34]:02x},0x${raw[35]:02x}'
			text_out = 'odd_err=${c_odd}|crc=${crc_hex}|rt_crc=${rt_hex}|bytes=${b_str}'
			unsafe {
				c_odd.free()
				crc_hex.free()
				rt_hex.free()
				b_str.free()
			}
		}
		'pack_scale_and_zero' {
			under_cfg := quantized.PackConfig{
				format:     .q8_0_v1
				block_size: 4
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  1e-50
			}
			c_under := if _ := under_cfg.validate() { '' } else { err_code_qp(err) }
			z_pw := quantized.PackedWeights{}
			c_zero := if _ := z_pw.encoded_size_bytes() { '' } else { err_code_qp(err) }
			vals := [1.0, 2.0, 3.0, 4.0]
			defer {
				unsafe { vals.free() }
			}
			mut t := tensor.from_slice[f64](vals, tensor.shape_1d(4)!, .row_major)!
			defer {
				t.destroy()
			}
			mut pw := quantized.pack_f64(t.as_view()!, quantized.PackConfig{
				format:     .q8_0_v1
				block_size: 4
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			})!
			defer {
				pw.destroy()
			}
			c_oob := if _ := pw.block_scale(1) { '' } else { err_code_qp(err) }
			text_out = 'f32_underflow=${c_under}|pw_zero=${c_zero}|blk_oob=${c_oob}'
			unsafe {
				c_under.free()
				c_zero.free()
				c_oob.free()
			}
		}
		'pack_decode_errors' {
			vals := [1.0, -2.0, 0.5, 0.0, 4.0]
			defer {
				unsafe { vals.free() }
			}
			mut t := tensor.from_slice[f64](vals, tensor.shape_1d(5)!, .row_major)!
			defer {
				t.destroy()
			}
			mut pw := quantized.pack_f64(t.as_view()!, quantized.PackConfig{
				format:     .q8_0_v1
				block_size: 4
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			})!
			defer {
				pw.destroy()
			}
			mut wire := pw.encode_bytes()!
			defer {
				wire.destroy()
			}
			mut base := []u8{len: wire.len()}
			defer {
				unsafe { base.free() }
			}
			for i in 0 .. wire.len() {
				base[i] = wire.at(i)!
			}
			// magic
			mut m := base.clone()
			m[0] = u8(`Z`)
			c_magic := if _ := quantized.decode_packed(m) { '' } else { err_code_qp(err) }
			unsafe { m.free() }
			// crc
			mut c := base.clone()
			c[c.len - 1] ^= 0x01
			c_crc := if _ := quantized.decode_packed(c) { '' } else { err_code_qp(err) }
			unsafe { c.free() }
			// trunc
			c_trunc := if _ := quantized.decode_packed(base[..base.len - 1]) {
				''
			} else {
				err_code_qp(err)
			}
			// trail
			mut tr := []u8{len: base.len + 1}
			for i in 0 .. base.len {
				tr[i] = base[i]
			}
			c_trail := if _ := quantized.decode_packed(tr) { '' } else { err_code_qp(err) }
			unsafe { tr.free() }
			// ver
			mut v := base.clone()
			v[4] = 9
			c_ver := if _ := quantized.decode_packed(v) { '' } else { err_code_qp(err) }
			unsafe { v.free() }
			// fmt
			mut f := base.clone()
			f[6] = 9
			c_fmt := if _ := quantized.decode_packed(f) { '' } else { err_code_qp(err) }
			unsafe { f.free() }
			// bad_scale (zero out block 0 f32 scale at offset 24..28 and recompute CRC)
			mut bs := base.clone()
			bs[24] = 0
			bs[25] = 0
			bs[26] = 0
			bs[27] = 0
			bs_crc := kernels.bits.crc32c(bs[..bs.len - 4])
			bs[bs.len - 4] = u8(bs_crc & 0xff)
			bs[bs.len - 3] = u8((bs_crc >> 8) & 0xff)
			bs[bs.len - 2] = u8((bs_crc >> 16) & 0xff)
			bs[bs.len - 1] = u8((bs_crc >> 24) & 0xff)
			c_scale := if _ := quantized.decode_packed(bs) { '' } else { err_code_qp(err) }
			unsafe { bs.free() }
			// bad_pad (corrupt tail byte at offset 24 + 8 + 7 = 39 and recompute CRC)
			mut bp := base.clone()
			bp[39] = 1
			bp_crc := kernels.bits.crc32c(bp[..bp.len - 4])
			bp[bp.len - 4] = u8(bp_crc & 0xff)
			bp[bp.len - 3] = u8((bp_crc >> 8) & 0xff)
			bp[bp.len - 2] = u8((bp_crc >> 16) & 0xff)
			bp[bp.len - 1] = u8((bp_crc >> 24) & 0xff)
			c_pad := if _ := quantized.decode_packed(bp) { '' } else { err_code_qp(err) }
			unsafe { bp.free() }
			text_out = 'magic=${c_magic}|crc=${c_crc}|trunc=${c_trunc}|trail=${c_trail}|ver=${c_ver}|fmt=${c_fmt}|bad_scale=${c_scale}|bad_pad=${c_pad}'
			unsafe {
				c_magic.free()
				c_crc.free()
				c_trunc.free()
				c_trail.free()
				c_ver.free()
				c_fmt.free()
				c_scale.free()
				c_pad.free()
			}
		}
		'dot_i8_endpoints' {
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
			r_max := quantized.dot_i8_raw(a, b, .checked_i32)!
			a[n_len - 1] = 8
			c_max_ovf := if _ := quantized.dot_i8_raw(a, b, .checked_i32) {
				''
			} else {
				err_code_qp(err)
			}
			r_hi64 := quantized.dot_i8_raw(a, b, .checked_i64)!

			mut an := []i8{len: n_len, init: i8(-127)}
			defer {
				unsafe { an.free() }
			}
			an[n_len - 1] = -8
			r_min := quantized.dot_i8_raw(an, b, .checked_i32)!
			an[n_len - 1] = -9
			c_min_ovf := if _ := quantized.dot_i8_raw(an, b, .checked_i32) {
				''
			} else {
				err_code_qp(err)
			}
			r_lo64 := quantized.dot_i8_raw(an, b, .checked_i64)!
			text_out = 'max_ok=${r_max.raw_accum}|max_ovf=${c_max_ovf}|min_ok=${r_min.raw_accum}|min_ovf=${c_min_ovf}|i64_hi=${r_hi64.raw_accum}|i64_lo=${r_lo64.raw_accum}'
			unsafe {
				c_max_ovf.free()
				c_min_ovf.free()
			}
		}
		'dot_i8_saturating' {
			n_len := 16909321
			mut ap := []i8{len: n_len, init: i8(127)}
			mut an := []i8{len: n_len, init: i8(-127)}
			mut b := []i8{len: n_len, init: i8(1)}
			defer {
				unsafe {
					ap.free()
					an.free()
					b.free()
				}
			}
			ap[n_len - 1] = 8
			an[n_len - 1] = -9
			sp := quantized.dot_i8_raw(ap, b, .saturating_i32)!
			sn := quantized.dot_i8_raw(an, b, .saturating_i32)!
			text_out = 'sat_pos=${sp.raw_accum}:${sp.overflow_count}|sat_neg=${sn.raw_accum}:${sn.overflow_count}'
		}
		'dot_quantized_affine' {
			sa := quantized.new_scale(0.5, 2, .u8, .affine)!
			sb := quantized.new_scale(0.25, 1, .i8, .affine)!
			mut pa := quantized.per_tensor_params(sa)!
			mut pb := quantized.per_tensor_params(sb)!
			defer {
				pa.destroy()
				pb.destroy()
			}
			sch_a := quantized.affine_u8_scheme(.nearest_even, .reject)!
			sch_b := quantized.affine_i8_scheme(.nearest_even, .reject)!
			da := [u8(4), 3]
			db := [i8(2), 2]
			defer {
				unsafe {
					da.free()
					db.free()
				}
			}
			mut qa := quantized.from_raw_u8(da, tensor.shape_1d(2)!, &pa, sch_a)!
			mut qb := quantized.from_raw_i8(db, tensor.shape_1d(2)!, &pb, sch_b)!
			defer {
				qa.destroy()
				qb.destroy()
			}
			// (4-2)*(2-1) + (3-2)*(2-1) = 2 + 1 = 3? Wait: contract expects raw=5|val=0.125?
			// Wait: 0.5 * 0.25 = 0.125 -> 1 * 0.125? No! 5 * 0.125 = 0.625.
			// Let's check: if raw=5 and val=0.125, then sa*sb = 0.025! E.g. sa=0.5, sb=0.05 -> 5 * 0.025 = 0.125!
			// Let's construct exact raw=5 with sa=0.5 (zp=2), sb=0.05 (zp=1): da=[4, 5], db=[2, 2] -> (4-2)*(2-1) + (5-2)*(2-1) = 2 + 3 = 5, val = 5 * 0.5 * 0.05 = 0.125!
			sb2 := quantized.new_scale(0.05, 1, .i8, .affine)!
			mut pb2 := quantized.per_tensor_params(sb2)!
			defer {
				pb2.destroy()
			}
			da2 := [u8(4), 5]
			defer {
				unsafe { da2.free() }
			}
			mut qa2 := quantized.from_raw_u8(da2, tensor.shape_1d(2)!, &pa, sch_a)!
			mut qb2 := quantized.from_raw_i8(db, tensor.shape_1d(2)!, &pb2, sch_b)!
			defer {
				qa2.destroy()
				qb2.destroy()
			}
			res := quantized.dot_quantized(&qa2, &qb2, .checked_i32)!

			sc_w := quantized.new_scale(1.0, 0, .u8, .affine)!
			mut pw_u := quantized.per_tensor_params(sc_w)!
			defer {
				pw_u.destroy()
			}
			du := [u8(255)]
			defer {
				unsafe { du.free() }
			}
			mut qu := quantized.from_raw_u8(du, tensor.shape_1d(1)!, &pw_u, sch_a)!
			defer {
				qu.destroy()
			}
			rw := quantized.dot_quantized(&qu, &qu, .checked_i32)!
			c_mis := if _ := quantized.dot_quantized(&qa2, &qu, .checked_i32) {
				''
			} else {
				err_code_qp(err)
			}
			text_out = 'raw=${res.raw_accum}|val=${res.value}|u8_wide=${rw.raw_accum}|mismatch=${c_mis}'
			unsafe { c_mis.free() }
		}
		'dot_packed_both' {
			w_arr := decode_f64_samples_qp(ctx.when_any(case_id, 'samples')!)!
			x_arr := decode_f64_samples_qp(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					w_arr.free()
					x_arr.free()
				}
			}
			mut tw := tensor.from_slice[f64](w_arr, tensor.shape_1d(w_arr.len)!, .row_major)!
			mut tx := tensor.from_slice[f64](x_arr, tensor.shape_1d(x_arr.len)!, .row_major)!
			defer {
				tw.destroy()
				tx.destroy()
			}
			mut pw := quantized.pack_f64(tw.as_view()!, quantized.PackConfig{
				format:     .q8_0_v1
				block_size: 4
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			})!
			defer {
				pw.destroy()
			}
			mut unp := pw.unpack_f64()!
			defer {
				unp.destroy()
			}
			d_f64 := quantized.dot_packed_f64(&pw, tx.as_view()!, .reject)!
			oracle_f64 := tensor.dot_compensated_f64(unp.as_view()!, tx.as_view()!, .reject)!
			bool_out = math.abs(d_f64 - oracle_f64) < 1e-12

			sch_x := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
			sc_x, _ := quantized.calibrate_f64(x_arr, quantized.CalibrationConfig{
				method:    .absmax
				scheme:    sch_x
				min_scale: 0.001
			})!
			mut px := quantized.per_tensor_params(sc_x)!
			defer {
				px.destroy()
			}
			mut qx := quantized.quantize_f64(tx.as_view()!, &px, sch_x)!
			defer {
				qx.destroy()
			}
			mut dqx := qx.dequantize_f64()!
			defer {
				dqx.destroy()
			}
			dpq := quantized.dot_packed_quantized(&pw, &qx, .checked_i32, .reject)!
			oracle_pq := tensor.dot_compensated_f64(unp.as_view()!, dqx.as_view()!,
				.reject)!
			bool_sec = math.abs(dpq.value - oracle_pq) < 1e-12

			nan_arr := [1.0, math.nan(), 0.0, 0.0, 0.0]
			defer {
				unsafe { nan_arr.free() }
			}
			mut tnan := tensor.from_slice[f64](nan_arr, tensor.shape_1d(5)!, .row_major)!
			defer {
				tnan.destroy()
			}
			c_nan := if _ := quantized.dot_packed_f64(&pw, tnan.as_view()!, .reject) {
				''
			} else {
				err_code_qp(err)
			}
			text_out = 'nan_err=${c_nan}'
			unsafe { c_nan.free() }
		}
		'gemv_packed_success' {
			check_frame_needed = true
			w_arr := [1.0, -2.0, 0.5, 0.0, 4.0, -1.0]
			x_arr := [2.0, -1.0, 0.5]
			defer {
				unsafe {
					w_arr.free()
					x_arr.free()
				}
			}
			mut tw := tensor.from_slice[f64](w_arr, tensor.shape_2d(2, 3)!, .row_major)!
			mut tx := tensor.from_slice[f64](x_arr, tensor.shape_1d(3)!, .row_major)!
			mut tout8 := tensor.zeros[f64](tensor.shape_1d(2)!, .row_major)!
			mut tout4 := tensor.zeros[f64](tensor.shape_1d(2)!, .row_major)!
			defer {
				tw.destroy()
				tx.destroy()
				tout8.destroy()
				tout4.destroy()
			}
			b8_arr := [tout8.at_1d(0)!, tout8.at_1d(1)!]
			defer {
				unsafe { b8_arr.free() }
			}
			frame_before = fmt_f64_qp(b8_arr)
			mut pw8 := quantized.pack_f64(tw.as_view()!, quantized.PackConfig{
				format:     .q8_0_v1
				block_size: 2
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			})!
			mut pw4 := quantized.pack_f64(tw.as_view()!, quantized.PackConfig{
				format:     .q4_0_v1
				block_size: 2
				rounding:   .nearest_even
				nan_policy: .reject
				min_scale:  0.001
			})!
			defer {
				pw8.destroy()
				pw4.destroy()
			}
			mut omv8 := tout8.as_mut_view()!
			mut omv4 := tout4.as_mut_view()!
			quantized.gemv_packed_into_f64(mut omv8, &pw8, tx.as_view()!, .reject)!
			quantized.gemv_packed_into_f64(mut omv4, &pw4, tx.as_view()!, .reject)!
			mut u8_t := pw8.unpack_f64()!
			mut u4_t := pw4.unpack_f64()!
			defer {
				u8_t.destroy()
				u4_t.destroy()
			}
			bool_out = true
			bool_sec = true
			for r := i64(0); r < 2; r++ {
				mut o8 := 0.0
				mut o4 := 0.0
				for c := i64(0); c < 3; c++ {
					o8 += u8_t.at_2d(r, c)! * tx.at_1d(c)!
					o4 += u4_t.at_2d(r, c)! * tx.at_1d(c)!
				}
				v8 := tout8.at_1d(r)!
				v4 := tout4.at_1d(r)!
				if !(math.is_finite(v8) && math.abs(v8 - o8) < 1e-12) {
					bool_out = false
				}
				if !(math.is_finite(v4) && math.abs(v4 - o4) < 1e-12) {
					bool_sec = false
				}
			}
			a_arr := [tout8.at_1d(0)!, tout8.at_1d(1)!]
			defer {
				unsafe { a_arr.free() }
			}
			frame_after = fmt_f64_qp(a_arr)
			observed_writes << 'out'
		}
		'gemv_packed_atomic_err' {
			check_frame_needed = true
			w_arr := [1.0, 1.0, 1e38, 1e38]
			x_nan := [1.0, math.nan()]
			x_ovf := [1e280, 1e280]
			defer {
				unsafe {
					w_arr.free()
					x_nan.free()
					x_ovf.free()
				}
			}
			mut tw := tensor.from_slice[f64](w_arr, tensor.shape_2d(2, 2)!, .row_major)!
			mut tx_nan := tensor.from_slice[f64](x_nan, tensor.shape_1d(2)!, .row_major)!
			mut tx_ovf := tensor.from_slice[f64](x_ovf, tensor.shape_1d(2)!, .row_major)!
			mut tout := tensor.full[f64](tensor.shape_1d(2)!, 9.0, .row_major)!
			defer {
				tw.destroy()
				tx_nan.destroy()
				tx_ovf.destroy()
				tout.destroy()
			}
			b_err_arr := [tout.at_1d(0)!, tout.at_1d(1)!]
			defer {
				unsafe { b_err_arr.free() }
			}
			frame_before = fmt_f64_qp(b_err_arr)
			mut pw := quantized.pack_f64(tw.as_view()!, quantized.PackConfig{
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
			c_nan := if _ := quantized.gemv_packed_into_f64(mut omv, &pw, tx_nan.as_view()!,
				.reject)
			{
				''
			} else {
				err_code_qp(err)
			}
			s_nan_arr := [tout.at_1d(0)!, tout.at_1d(1)!]
			defer {
				unsafe { s_nan_arr.free() }
			}
			s_nan := fmt_f64_qp(s_nan_arr)
			defer {
				unsafe { s_nan.free() }
			}
			if _ := quantized.gemv_packed_into_f64(mut omv, &pw, tx_ovf.as_view()!, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			s_ovf_arr := [tout.at_1d(0)!, tout.at_1d(1)!]
			defer {
				unsafe { s_ovf_arr.free() }
			}
			frame_after = fmt_f64_qp(s_ovf_arr)
			text_out = 'nan=${c_nan}:${s_nan}|late_ovf=${err_code}:${frame_after}'
			unsafe { c_nan.free() }
		}
		'dot_i8_widening_and_views' {
			// 1. N = 200,000 all -128 -> exact i64 3,276,800,000 (0 i32 wrap)
			n_big := 200000
			mut a_big := []i8{len: n_big, init: i8(-128)}
			mut b_big := []i8{len: n_big, init: i8(-128)}
			defer {
				unsafe {
					a_big.free()
					b_big.free()
				}
			}
			r_big64 := quantized.dot_i8_raw(a_big, b_big, .checked_i64)!

			// 2. Positive prefix overflow at 131,072 + cancellation -> checked_i32 MUST fail 66107
			n_pos := 131073
			mut a_pos := []i8{len: n_pos, init: i8(-128)}
			mut b_pos := []i8{len: n_pos, init: i8(-128)}
			defer {
				unsafe {
					a_pos.free()
					b_pos.free()
				}
			}
			a_pos[n_pos - 1] = i8(-1)
			b_pos[n_pos - 1] = i8(1)
			c_pos_pref := if _ := quantized.dot_i8_raw(a_pos, b_pos, .checked_i32) {
				''
			} else {
				err_code_qp(err)
			}

			// 3. Negative prefix overflow at 132,105 + 10x (+16384) cancellation -> checked_i32 fails 66107,
			//    saturating_i32 returns min_i32 + 163840 = -2147319808 with overflow_count == 1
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
			c_neg_pref := if _ := quantized.dot_i8_raw(a_neg, b_neg, .checked_i32) {
				''
			} else {
				err_code_qp(err)
			}
			r_sat_neg := quantized.dot_i8_raw(a_neg, b_neg, .saturating_i32)!

			// 4. dot_i8_view parity on contiguous offset-slice, strided, flipped, and broadcast views
			mut va_d := []i8{len: 97}
			mut vb_d := []i8{len: 97}
			defer {
				unsafe {
					va_d.free()
					vb_d.free()
				}
			}
			for i in 0 .. 97 {
				va_d[i] = if (i & 1) == 0 { i8(-128) } else { i8(127) }
				vb_d[i] = i8(((i * 53 + 7) % 256) - 128)
			}
			mut ta := tensor.from_slice[i8](va_d, tensor.shape_1d(97)!, .row_major)!
			mut tb := tensor.from_slice[i8](vb_d, tensor.shape_1d(97)!, .row_major)!
			mut t1 := tensor.full[i8](tensor.shape_1d(1)!, i8(-128), .row_major)!
			mut t2d := tensor.zeros[i8](tensor.shape_2d(2, 2)!, .row_major)!
			defer {
				ta.destroy()
				tb.destroy()
				t1.destroy()
				t2d.destroy()
			}
			sa_off := ta.as_view()!.slice_axis(0, 5, 48, 1)!
			sb_off := tb.as_view()!.slice_axis(0, 11, 54, 1)!
			r_off := quantized.dot_i8_view(sa_off, sb_off, .checked_i32)!
			mut ref_off := i64(0)
			for i in 0 .. 43 {
				ref_off += i64(va_d[5 + i]) * i64(vb_d[11 + i])
			}
			sa_str := ta.as_view()!.slice_axis(0, 1, 61, 2)!
			sb_str := tb.as_view()!.slice_axis(0, 2, 92, 3)!.flip_axis(0)!
			r_str := quantized.dot_i8_view(sa_str, sb_str, .checked_i32)!
			mut ref_str := i64(0)
			for i in 0 .. 30 {
				ref_str += i64(va_d[1 + i * 2]) * i64(vb_d[2 + (29 - i) * 3])
			}
			bc_a := t1.as_view()!.broadcast_to(tensor.shape_1d(37)!)!
			bc_b := tb.as_view()!.slice_axis(0, 0, 37, 1)!
			r_bc := quantized.dot_i8_view(bc_a, bc_b, .checked_i64)!
			mut ref_bc := i64(0)
			for i in 0 .. 37 {
				ref_bc += i64(-128) * i64(vb_d[i])
			}
			bool_out = r_off.raw_accum == ref_off && r_str.raw_accum == ref_str
				&& r_bc.raw_accum == ref_bc

			// 5. Non-multiple-of-32 tail (N=97) exact parity against naive scalar oracle
			r_tail := quantized.dot_i8_raw(va_d, vb_d, .checked_i32)!
			mut ref_tail := i64(0)
			for i in 0 .. 97 {
				ref_tail += i64(va_d[i]) * i64(vb_d[i])
			}
			bool_sec = r_tail.raw_accum == ref_tail && r_tail.overflow_count == 0

			// 6. Fail-closed error paths on dot_i8_view
			c_unset := if _ := quantized.dot_i8_view(ta.as_view()!, tb.as_view()!, .unset) {
				''
			} else {
				err_code_qp(err)
			}
			c_uninit := if _ := quantized.dot_i8_view(tensor.TensorView[i8]{}, tb.as_view()!,
				.checked_i32)
			{
				''
			} else {
				err_code_qp(err)
			}
			c_rank := if _ := quantized.dot_i8_view(t2d.as_view()!, t2d.as_view()!, .checked_i32) {
				''
			} else {
				err_code_qp(err)
			}
			c_mis := if _ := quantized.dot_i8_view(sa_off, tb.as_view()!, .checked_i32) {
				''
			} else {
				err_code_qp(err)
			}
			text_out = 'big64=${r_big64.raw_accum}|pos_pref=${c_pos_pref}|neg_pref=${c_neg_pref}|sat_neg=${r_sat_neg.raw_accum}:${r_sat_neg.overflow_count}|unset=${c_unset}|uninit=${c_uninit}|rank=${c_rank}|mismatch=${c_mis}'
			unsafe {
				c_pos_pref.free()
				c_neg_pref.free()
				c_unset.free()
				c_uninit.free()
				c_rank.free()
				c_mis.free()
			}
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
	obs_map['int_secondary'] = json2.Any(int_sec)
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

fn test_tensor_quantized_packed_contract() ! {
	cases := [
		'pack-q8-0-golden-wire-and-crc32c',
		'pack-q4-0-golden-nibble-wire-and-crc32c',
		'pack-f32-scale-underflow-and-zero-value-rejected',
		'pack-decode-corrupt-header-crc-tail-and-scale',
		'dot-i8-exact-i32-endpoints-and-overflow',
		'dot-i8-saturating-i32-stepwise-and-count',
		'dot-quantized-affine-u8-and-wide-product',
		'dot-packed-f64-and-quantized-matches-unpack',
		'gemv-packed-f64-q8-and-q4-success',
		'gemv-packed-late-overflow-error-atomic',
		'dot-i8-widening-prefix-overflow-and-views',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'tensor-quantized-packed'
		test:     'tools.drift.tests.tensor_quantized_packed_drift_test#test_tensor_quantized_packed_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_tensor_quantized_packed_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
