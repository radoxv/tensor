module main

import base.errors
import base.resources
import drift_v
import math
import memory
import tensor
import x.json2

fn decode_i64_samples(any_val json2.Any) ![]i64 {
	arr := any_val as []json2.Any
	mut out := []i64{cap: arr.len}
	for item in arr {
		match item {
			i64 { out << item }
			int { out << i64(item) }
			f64 { out << i64(item) }
			else { return error('sample item is not integer') }
		}
	}
	return out
}

fn decode_f64_samples_core(any_val json2.Any) ![]f64 {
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

fn fmt_f64_core(vals []f64) string {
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

fn fmt_shape_dims(s tensor.Shape) !string {
	mut dims := []i64{len: s.rank()}
	defer {
		unsafe { dims.free() }
	}
	_ = s.copy_dims_into(mut dims)!
	mut parts := []string{cap: dims.len}
	defer {
		unsafe { parts.free() }
	}
	for d in dims {
		parts << '${d}'
	}
	return parts.join(',')
}

fn collect_view_c_order(v tensor.TensorView[f64]) ![]f64 {
	n := int(v.numel())
	mut out := []f64{cap: n}
	if n == 0 {
		return out
	}
	r := v.rank()
	match r {
		1 {
			d0 := v.shape().dim(0)!
			for i := i64(0); i < d0; i++ {
				out << v.at_1d(i)!
			}
		}
		2 {
			d0 := v.shape().dim(0)!
			d1 := v.shape().dim(1)!
			for i := i64(0); i < d0; i++ {
				for j := i64(0); j < d1; j++ {
					out << v.at_2d(i, j)!
				}
			}
		}
		else {
			return error('unsupported rank in collect_view_c_order')
		}
	}
	return out
}

fn run_tensor_core_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut int_out := i64(0)
	mut text_out := ''
	mut observed_writes := []string{}
	mut check_frame_needed := true
	mut frame_before := 'empty'
	mut frame_after := 'empty'
	mut budget_before := '0'
	mut budget_after := '0'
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
			if budget_before != '0' {
				budget_before.free()
			}
			if budget_after != '0' {
				budget_after.free()
			}
		}
	}

	match op {
		'shape_broadcast' {
			da := decode_i64_samples(ctx.when_any(case_id, 'samples')!)!
			db := decode_i64_samples(ctx.when_any(case_id, 'samples_b')!)!
			defer {
				unsafe {
					da.free()
					db.free()
				}
			}
			sa := tensor.new_shape_i64(da)!
			sb := tensor.new_shape_i64(db)!
			if res := sa.broadcast(sb) {
				text_out = fmt_shape_dims(res)!
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'shape_overflow' {
			d0 := ctx.when_int(case_id, 'int_input')!
			d1 := ctx.when_int(case_id, 'int_arg')!
			dims := [d0, d1]
			defer {
				unsafe { dims.free() }
			}
			if _ := tensor.new_shape_i64(dims) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'shape_invalid_and_zero' {
			neg_dims := [i64(0), max_i64, -1]
			defer {
				unsafe { neg_dims.free() }
			}
			mut neg_code := ''
			if _ := tensor.new_shape_i64(neg_dims) {
			} else {
				neg_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut r17 := []int{len: 17, init: 1}
			defer {
				unsafe { r17.free() }
			}
			mut r17_code := ''
			if _ := tensor.new_shape(r17) {
			} else {
				r17_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			z := tensor.Shape{}
			z_empty := z.is_empty()
			if _ := z.dim(0) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			text_out = 'neg=${neg_code}|rank17=${r17_code}|zero_empty=${z_empty}'
			unsafe {
				neg_code.free()
				r17_code.free()
			}
		}
		'layout_negative_stride' {
			samples := decode_f64_samples_core(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut t := tensor.from_slice[f64](samples, tensor.shape_1d(4)!, .row_major)!
			defer {
				t.destroy()
			}
			fl := t.as_view()!.flip_axis(0)!
			fl_vals := collect_view_c_order(fl)!
			defer {
				unsafe { fl_vals.free() }
			}
			fl_str := fmt_f64_core(fl_vals)
			defer {
				unsafe { fl_str.free() }
			}
			mut oob_code := ''
			if _ := fl.at_1d(4) {
			} else {
				oob_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			l := fl.layout()
			text_out = '${fl_str}|c=${fl.is_c_contiguous()}|min=${l.min_offset()!}|max=${l.max_offset()!}|oob=${oob_code}'
			unsafe { oob_code.free() }
		}
		'layout_transpose_and_slice' {
			samples := decode_f64_samples_core(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut t := tensor.from_slice[f64](samples, tensor.shape_2d(2, 3)!, .row_major)!
			defer {
				t.destroy()
			}
			tr := t.transpose_2d()!
			tr_vals := collect_view_c_order(tr)!
			defer {
				unsafe { tr_vals.free() }
			}
			tr_str := fmt_f64_core(tr_vals)
			defer {
				unsafe { tr_str.free() }
			}
			sl := t.as_view()!.slice_axis(1, 0, 3, 2)!
			sl_row0 := [sl.at_2d(0, 0)!, sl.at_2d(0, 1)!]
			defer {
				unsafe { sl_row0.free() }
			}
			sl_str := fmt_f64_core(sl_row0)
			defer {
				unsafe { sl_str.free() }
			}
			dup_axes := [0, 0]
			oob_axes := [0, 2]
			defer {
				unsafe {
					dup_axes.free()
					oob_axes.free()
				}
			}
			mut dup_code := ''
			if _ := t.transpose(dup_axes) {
			} else {
				dup_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut oob_code := ''
			if _ := t.transpose(oob_axes) {
			} else {
				oob_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'tr=${tr_str}|sl=${sl_str}|dup=${dup_code}|oob=${oob_code}'
			unsafe {
				dup_code.free()
				oob_code.free()
			}
		}
		'view_reshape' {
			samples := decode_f64_samples_core(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut t := tensor.from_slice[f64](samples, tensor.shape_2d(2, 3)!, .row_major)!
			defer {
				t.destroy()
			}
			v := t.as_view()!
			c_rv := v.reshape_view(tensor.shape_2d(3, 2)!)!
			c_vals := collect_view_c_order(c_rv)!
			defer {
				unsafe { c_vals.free() }
			}
			c_str := fmt_f64_core(c_vals)
			defer {
				unsafe { c_str.free() }
			}
			fl1 := v.reshape_view(tensor.shape_1d(6)!)!.flip_axis(0)!
			fl_rv := fl1.reshape_view(tensor.shape_2d(2, 3)!)!
			fl_vals := collect_view_c_order(fl_rv)!
			defer {
				unsafe { fl_vals.free() }
			}
			fl_str := fmt_f64_core(fl_vals)
			defer {
				unsafe { fl_str.free() }
			}
			tr := v.transpose_2d()!
			mut tr_err := ''
			if _ := tr.reshape_view(tensor.shape_1d(6)!) {
			} else {
				tr_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut cp := tr.reshape_copy(tensor.shape_1d(6)!, .row_major)!
			defer {
				cp.destroy()
			}
			cp_vals := collect_view_c_order(cp.as_view()!)!
			defer {
				unsafe { cp_vals.free() }
			}
			cp_str := fmt_f64_core(cp_vals)
			defer {
				unsafe { cp_str.free() }
			}
			text_out = 'contig=${c_str}|flipped=${fl_str}|tr_err=${tr_err}|copy=${cp_str}'
			unsafe { tr_err.free() }
		}
		'mut_view_self_overlap' {
			samples := decode_f64_samples_core(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut buf := memory.buffer[f64](4)!
			defer {
				buf.destroy()
			}
			for i in 0 .. 4 {
				buf.set(i, samples[i])!
			}
			mv := buf.as_mut_view()!
			bcast_s := [i64(0), 1]
			noninj_s := [i64(1), 1]
			defer {
				unsafe {
					bcast_s.free()
					noninj_s.free()
				}
			}
			l_bcast := tensor.from_shape_strides(tensor.shape_2d(2, 2)!, bcast_s, 0, 2)!
			l_noninj := tensor.from_shape_strides(tensor.shape_2d(2, 2)!, noninj_s, 0,
				4)!
			mut bcast_code := ''
			if _ := tensor.mut_view_from_memory[f64](mv, l_bcast) {
			} else {
				bcast_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut noninj_code := ''
			if _ := tensor.mut_view_from_memory[f64](mv, l_noninj) {
			} else {
				noninj_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut tmv := tensor.mut_view_from_memory[f64](mv, tensor.contiguous_layout(tensor.shape_1d(4)!,
				.row_major)!)!
			fl_mv := tmv.flip_axis_mut(0)!
			fl_vals := collect_view_c_order(fl_mv.as_view()!)!
			defer {
				unsafe { fl_vals.free() }
			}
			fl_str := fmt_f64_core(fl_vals)
			defer {
				unsafe { fl_str.free() }
			}
			text_out = 'bcast=${bcast_code}|noninj=${noninj_code}|flip_mut=${fl_str}'
			unsafe {
				bcast_code.free()
				noninj_code.free()
			}
		}
		'tensor_lifecycle_aligned' {
			align := u64(ctx.when_int(case_id, 'int_arg')!)
			mut sc := tensor.zeros[f64](tensor.scalar_shape(), .row_major)!
			defer {
				sc.destroy()
			}
			mut emp := tensor.zeros[f64](tensor.shape_2d(0, 4)!, .row_major)!
			defer {
				emp.destroy()
			}
			mut al := tensor.aligned_zeros[f64](tensor.shape_1d(8)!, .row_major, align)!
			is_al := al.as_memory_view()!.address()! % align == 0
			al.destroy()
			al.destroy()
			mut bad_al_code := ''
			if _ := tensor.aligned_zeros[f64](tensor.shape_1d(4)!, .row_major, 3) {
			} else {
				bad_al_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut after_code := ''
			if _ := al.at_1d(0) {
			} else {
				after_code = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'scalar_rank=${sc.rank()}|scalar_numel=${sc.numel()}|empty_numel=${emp.numel()}|aligned=${is_al}|bad_align=${bad_al_code}|after_destroy=${after_code}'
			unsafe {
				bad_al_code.free()
				after_code.free()
			}
		}
		'tensor_budget_limit' {
			lim := u64(ctx.when_int(case_id, 'int_limit')!)
			cnt := ctx.when_int(case_id, 'int_arg')!
			mut budget := resources.new_budget(resources.BudgetOptions{
				limits:            resources.Limits{
					soft: resources.finite_limit(lim)
					hard: resources.finite_limit(lim)
				}
				max_active_leases: 4
			})!
			defer {
				budget.destroy()
			}
			budget_before = '${budget.used()}'
			if _ := tensor.zeros_with_budget[f64](tensor.shape_1d(cnt)!, .row_major, mut
				budget)
			{
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			used_now := budget.used()
			budget_after = '${used_now}'
			int_out = i64(used_now)
		}
		'view_copy_overlap' {
			check_frame_needed = true
			samples := decode_f64_samples_core(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut t := tensor.from_slice[f64](samples, tensor.shape_1d(4)!, .row_major)!
			defer {
				t.destroy()
			}
			before_vals := collect_view_c_order(t.as_view()!)!
			defer {
				unsafe { before_vals.free() }
			}
			frame_before = fmt_f64_core(before_vals)
			mut dst := t.as_mut_view()!
			if _ := t.copy_into(mut dst, .forbid_overlap) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			after_vals := collect_view_c_order(t.as_view()!)!
			defer {
				unsafe { after_vals.free() }
			}
			frame_after = fmt_f64_core(after_vals)
			text_out = frame_after.clone()
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	if check_frame_needed {
		mut out_frame := map[string]json2.Any{}
		out_frame['before'] = json2.Any(frame_before)
		out_frame['after'] = json2.Any(frame_after)
		mut budget_frame := map[string]json2.Any{}
		budget_frame['before'] = json2.Any(budget_before)
		budget_frame['after'] = json2.Any(budget_after)
		mut frame_map := map[string]json2.Any{}
		frame_map['out'] = json2.Any(out_frame)
		frame_map['budget'] = json2.Any(budget_frame)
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

fn test_tensor_core_contract() ! {
	cases := [
		'shape-broadcast-numpy-compatible',
		'shape-broadcast-zero-dim-compatible',
		'shape-broadcast-incompatible-rejected',
		'shape-product-overflow-rejected',
		'shape-zero-value-and-invalid-dims-rejected',
		'layout-negative-stride-flip-and-oob',
		'layout-transpose-slice-and-invalid-axes',
		'view-reshape-coalesced-and-transposed-rejected',
		'view-mutable-self-overlap-and-hierarchical-accept',
		'tensor-scalar-empty-aligned-and-destroy',
		'tensor-budget-limit-exceeded-zero-alloc',
		'view-copy-into-overlap-forbid-atomic',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'tensor-core'
		test:     'tools.drift.tests.tensor_core_drift_test#test_tensor_core_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_tensor_core_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
