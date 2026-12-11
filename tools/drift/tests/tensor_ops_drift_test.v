module main

import base.errors
import drift_v
import math
import memory
import tensor
import x.json2

fn decode_f64_samples_ops(any_val json2.Any) ![]f64 {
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

fn fmt_f64_ops(vals []f64) string {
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

fn fmt_num_ops(v f64) string {
	if v == math.trunc(v) && math.abs(v) < 9e15 {
		return '${i64(v)}'
	}
	return '${v}'
}

fn run_tensor_ops_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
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
		'ops_sum_dot_strided' {
			va := decode_f64_samples_ops(ctx.when_any(case_id, 'samples')!)!
			vb := decode_f64_samples_ops(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					va.free()
					vb.free()
				}
			}
			mut ta := tensor.from_slice[f64](va, tensor.shape_1d(4)!, .row_major)!
			mut tb := tensor.from_slice[f64](vb, tensor.shape_1d(4)!, .row_major)!
			defer {
				ta.destroy()
				tb.destroy()
			}
			a := ta.as_view()!
			b := tb.as_view()!
			af := a.flip_axis(0)!
			s := tensor.sum_f64(a, .strict, .reject)!
			fs := tensor.sum_f64(af, .strict, .reject)!
			comp_arr := [1e16, 1.0, -1e16]
			defer {
				unsafe { comp_arr.free() }
			}
			mut tc := tensor.from_slice[f64](comp_arr, tensor.shape_1d(3)!, .row_major)!
			defer {
				tc.destroy()
			}
			comp := tensor.sum_compensated_f64(tc.as_view()!, .reject)!
			d := tensor.dot_f64(a, b, .strict, .reject)!
			fd := tensor.dot_f64(af, b, .strict, .reject)!
			s_str := fmt_num_ops(s)
			fs_str := fmt_num_ops(fs)
			comp_str := fmt_num_ops(comp)
			d_str := fmt_num_ops(d)
			fd_str := fmt_num_ops(fd)
			text_out = 'sum=${s_str}|flipped_sum=${fs_str}|comp=${comp_str}|dot=${d_str}|flipped_dot=${fd_str}'
			unsafe {
				s_str.free()
				fs_str.free()
				comp_str.free()
				d_str.free()
				fd_str.free()
			}
		}
		'ops_sum_errors' {
			va := decode_f64_samples_ops(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { va.free() }
			}
			mut ta := tensor.from_slice[f64](va, tensor.shape_1d(2)!, .row_major)!
			defer {
				ta.destroy()
			}
			mut unset_code := ''
			if _ := tensor.sum_f64(ta.as_view()!, .unset, .reject) {
			} else {
				unset_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			nan_arr := [1.0, math.nan()]
			defer {
				unsafe { nan_arr.free() }
			}
			mut tn := tensor.from_slice[f64](nan_arr, tensor.shape_1d(2)!, .row_major)!
			defer {
				tn.destroy()
			}
			if _ := tensor.sum_f64(tn.as_view()!, .strict, .reject) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			text_out = 'unset=${unset_code}|nan=${err_code}'
			unsafe { unset_code.free() }
		}
		'ops_add_broadcast' {
			check_frame_needed = true
			va := decode_f64_samples_ops(ctx.when_any(case_id, 'samples')!)!
			vb := decode_f64_samples_ops(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					va.free()
					vb.free()
				}
			}
			mut ta := tensor.from_slice[f64](va, tensor.shape_2d(2, 1)!, .row_major)!
			mut tb := tensor.from_slice[f64](vb, tensor.shape_2d(1, 2)!, .row_major)!
			mut tout := tensor.zeros[f64](tensor.shape_2d(2, 2)!, .row_major)!
			defer {
				ta.destroy()
				tb.destroy()
				tout.destroy()
			}
			before_arr := [tout.at_2d(0, 0)!, tout.at_2d(0, 1)!, tout.at_2d(1, 0)!, tout.at_2d(1, 1)!]
			defer {
				unsafe { before_arr.free() }
			}
			frame_before = fmt_f64_ops(before_arr)
			mut omv := tout.as_mut_view()!
			tensor.add_into_f64(mut omv, ta.as_view()!, tb.as_view()!, .forbid_overlap,
				.reject)!
			after_arr := [tout.at_2d(0, 0)!, tout.at_2d(0, 1)!, tout.at_2d(1, 0)!, tout.at_2d(1, 1)!]
			defer {
				unsafe { after_arr.free() }
			}
			frame_after = fmt_f64_ops(after_arr)
			text_out = frame_after.clone()
			observed_writes << 'out'
		}
		'ops_add_overlap_atomic' {
			check_frame_needed = true
			va := decode_f64_samples_ops(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { va.free() }
			}
			mut to := tensor.from_slice[f64](va, tensor.shape_2d(2, 2)!, .row_major)!
			defer {
				to.destroy()
			}
			b_arr := [to.at_2d(0, 0)!, to.at_2d(0, 1)!, to.at_2d(1, 0)!, to.at_2d(1, 1)!]
			defer {
				unsafe { b_arr.free() }
			}
			frame_before = fmt_f64_ops(b_arr)
			mut omv := to.as_mut_view()!
			mut c1 := ''
			if _ := tensor.add_into_f64(mut omv, to.as_view()!, to.as_view()!, .forbid_overlap,
				.reject)
			{
			} else {
				c1 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			s1_arr := [to.at_2d(0, 0)!, to.at_2d(0, 1)!, to.at_2d(1, 0)!, to.at_2d(1, 1)!]
			defer {
				unsafe { s1_arr.free() }
			}
			s1_str := fmt_f64_ops(s1_arr)
			defer {
				unsafe { s1_str.free() }
			}
			// Staggered overlap on 1D subviews [1..4] vs [0..3]
			mut buf := memory.buffer[f64](4)!
			defer {
				buf.destroy()
			}
			for i in 0 .. 4 {
				buf.set(i, va[i])!
			}
			mut sub_out := tensor.mut_view_from_memory[f64](buf.mut_view(1, 4)!, tensor.contiguous_layout(tensor.shape_1d(3)!,
				.row_major)!)!
			sub_a := tensor.view_from_memory[f64](buf.view(0, 3)!, tensor.contiguous_layout(tensor.shape_1d(3)!,
				.row_major)!)!
			mut c2 := ''
			if _ := tensor.add_into_f64(mut sub_out, sub_a, sub_a, .allow_overlap, .reject) {
			} else {
				c2 = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			s2_arr := [buf.at(0)!, buf.at(1)!, buf.at(2)!, buf.at(3)!]
			defer {
				unsafe { s2_arr.free() }
			}
			s2_str := fmt_f64_ops(s2_arr)
			defer {
				unsafe { s2_str.free() }
			}
			// Transposed overlap
			if _ := tensor.add_into_f64(mut omv, to.transpose_2d()!, to.as_view()!,
				.allow_overlap, .reject)
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			s3_arr := [to.at_2d(0, 0)!, to.at_2d(0, 1)!, to.at_2d(1, 0)!, to.at_2d(1, 1)!]
			defer {
				unsafe { s3_arr.free() }
			}
			frame_after = fmt_f64_ops(s3_arr)
			text_out = 'forbid=${c1}:${s1_str}|staggered=${c2}:${s2_str}|transposed=${err_code}:${frame_after}'
			unsafe {
				c1.free()
				c2.free()
			}
		}
		'ops_scale_nan_atomic' {
			check_frame_needed = true
			va := decode_f64_samples_ops(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { va.free() }
			}
			mut ts := tensor.from_slice[f64](va, tensor.shape_1d(3)!, .row_major)!
			defer {
				ts.destroy()
			}
			b_arr := [ts.at_1d(0)!, ts.at_1d(1)!, ts.at_1d(2)!]
			defer {
				unsafe { b_arr.free() }
			}
			frame_before = fmt_f64_ops(b_arr)
			mut tsmv := ts.as_mut_view()!
			if _ := tensor.scale_into_f64(mut tsmv, ts.as_view()!, math.inf(1), .allow_overlap,
				.reject)
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			a_arr := [ts.at_1d(0)!, ts.at_1d(1)!, ts.at_1d(2)!]
			defer {
				unsafe { a_arr.free() }
			}
			frame_after = fmt_f64_ops(a_arr)
			text_out = frame_after.clone()
		}
		'ops_axpy_fma_bits' {
			check_frame_needed = true
			x_vals := [1.0 - math.pow(2.0, -27.0)]
			y_vals := [-1.0]
			defer {
				unsafe {
					x_vals.free()
					y_vals.free()
				}
			}
			alpha := 1.0 + math.pow(2.0, -27.0)
			mut tx := tensor.from_slice[f64](x_vals, tensor.shape_1d(1)!, .row_major)!
			mut tys := tensor.from_slice[f64](y_vals, tensor.shape_1d(1)!, .row_major)!
			mut tya := tensor.from_slice[f64](y_vals, tensor.shape_1d(1)!, .row_major)!
			defer {
				tx.destroy()
				tys.destroy()
				tya.destroy()
			}
			b_bits := '0x${math.f64_bits(tys.at_1d(0)!):016x}'
			frame_before = b_bits
			mut ys := tys.as_mut_view()!
			mut ya := tya.as_mut_view()!
			tensor.axpy_into_f64(mut ys, alpha, tx.as_view()!, .strict, .forbid_overlap,
				.reject)!
			tensor.axpy_into_f64(mut ya, alpha, tx.as_view()!, .approx, .forbid_overlap,
				.reject)!
			s_bits := '0x${math.f64_bits(tys.at_1d(0)!):016x}'
			a_bits := '0x${math.f64_bits(tya.at_1d(0)!):016x}'
			frame_after = s_bits.clone()
			text_out = 'strict=${s_bits}|approx=${a_bits}'
			unsafe {
				s_bits.free()
				a_bits.free()
			}
			observed_writes << 'out'
		}
		'ops_matmul_strided' {
			check_frame_needed = true
			va := decode_f64_samples_ops(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { va.free() }
			}
			mut tm := tensor.from_slice[f64](va, tensor.shape_2d(2, 3)!, .row_major)!
			mut mout := tensor.zeros[f64](tensor.shape_2d(2, 2)!, .row_major)!
			defer {
				tm.destroy()
				mout.destroy()
			}
			b_arr := [mout.at_2d(0, 0)!, mout.at_2d(0, 1)!, mout.at_2d(1, 0)!, mout.at_2d(1, 1)!]
			defer {
				unsafe { b_arr.free() }
			}
			frame_before = fmt_f64_ops(b_arr)
			mut momv := mout.as_mut_view()!
			tensor.matmul_into_f64(mut momv, tm.as_view()!, tm.transpose_2d()!, .strict,
				.reject)!
			a_arr := [mout.at_2d(0, 0)!, mout.at_2d(0, 1)!, mout.at_2d(1, 0)!, mout.at_2d(1, 1)!]
			defer {
				unsafe { a_arr.free() }
			}
			frame_after = fmt_f64_ops(a_arr)
			text_out = frame_after.clone()
			observed_writes << 'out'
		}
		'ops_matmul_overflow_atomic' {
			check_frame_needed = true
			a_ov := [1.0, 1.0, 1e308, 1e308]
			b_ov := [1.0, 1.0, 1.0, 1.0]
			defer {
				unsafe {
					a_ov.free()
					b_ov.free()
				}
			}
			mut tao := tensor.from_slice[f64](a_ov, tensor.shape_2d(2, 2)!, .row_major)!
			mut tbo := tensor.from_slice[f64](b_ov, tensor.shape_2d(2, 2)!, .row_major)!
			mut out_ov := tensor.full[f64](tensor.shape_2d(2, 2)!, 9.0, .row_major)!
			defer {
				tao.destroy()
				tbo.destroy()
				out_ov.destroy()
			}
			b_arr := [out_ov.at_2d(0, 0)!, out_ov.at_2d(0, 1)!, out_ov.at_2d(1, 0)!,
				out_ov.at_2d(1, 1)!]
			defer {
				unsafe { b_arr.free() }
			}
			frame_before = fmt_f64_ops(b_arr)
			mut omv_ov := out_ov.as_mut_view()!
			if _ := tensor.matmul_into_f64(mut omv_ov, tao.as_view()!, tbo.as_view()!,
				.strict, .reject)
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			a_arr := [out_ov.at_2d(0, 0)!, out_ov.at_2d(0, 1)!, out_ov.at_2d(1, 0)!,
				out_ov.at_2d(1, 1)!]
			defer {
				unsafe { a_arr.free() }
			}
			frame_after = fmt_f64_ops(a_arr)
			text_out = frame_after.clone()
		}
		'ops_sum_i64_checked' {
			vals := [max_i64, i64(1), i64(-2)]
			defer {
				unsafe { vals.free() }
			}
			mut t := tensor.from_slice[i64](vals, tensor.shape_1d(3)!, .row_major)!
			defer {
				t.destroy()
			}
			if _ := tensor.sum_i64(t.as_view()!, .checked) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'ops_sum_i64_sat_wrap' {
			vals := [max_i64, i64(1), i64(-1)]
			defer {
				unsafe { vals.free() }
			}
			mut t := tensor.from_slice[i64](vals, tensor.shape_1d(3)!, .row_major)!
			defer {
				t.destroy()
			}
			sat := tensor.sum_i64(t.as_view()!, .saturating)!
			wrap := tensor.sum_i64(t.as_view()!, .wrapping)!
			text_out = 'sat=${sat}|wrap=${wrap}'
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

fn test_tensor_ops_contract() ! {
	cases := [
		'ops-sum-and-dot-strict-strided',
		'ops-sum-unset-and-nan-rejected',
		'ops-add-into-broadcast-success',
		'ops-add-into-overlap-denied-atomic',
		'ops-scale-into-in-place-and-nan-atomic',
		'ops-axpy-into-strict-fma-discriminates',
		'ops-matmul-strided-success',
		'ops-matmul-late-overflow-error-atomic',
		'ops-sum-i64-checked-overflow-rejected',
		'ops-sum-i64-saturating-and-wrapping-exact',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'tensor-ops'
		test:     'tools.drift.tests.tensor_ops_drift_test#test_tensor_ops_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_tensor_ops_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
