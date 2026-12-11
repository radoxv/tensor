module main

import base.errors
import base.resources
import drift_v
import math
import tensor
import x.json2

fn decode_f64_samples_dlp(any_val json2.Any) ![]f64 {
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

fn fmt_f64_dlp(vals []f64) string {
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

fn dlp_view_helper(managed &tensor.DLManagedTensorVersioned, storage_elems i64) !tensor.TensorView[f64] {
	return unsafe { tensor.unsafe_view_from_dlpack[f64](managed, storage_elems) }
}

fn run_tensor_dlpack_case(mut ctx drift_v.DriftContext, case_id string) ! {
	op := ctx.when_str(case_id, 'operation')!
	mut ok := true
	mut err_code := ''
	mut category := ''
	mut bool_out := false
	mut bool_sec := false
	mut text_out := ''
	mut observed_writes := []string{}
	mut cap_before := 'none'
	mut cap_after := 'none'
	mut ten_before := 'none'
	mut ten_after := 'none'
	mut bud_before := 'none'
	mut bud_after := 'none'
	defer {
		unsafe {
			if ctx.in_mutation && observed_writes.cap > 0 {
				observed_writes.free()
			}
			if cap_before != 'none' {
				cap_before.free()
			}
			if cap_after != 'none' {
				cap_after.free()
			}
			if ten_before != 'none' {
				ten_before.free()
			}
			if ten_after != 'none' {
				ten_after.free()
			}
			if bud_before != 'none' {
				bud_before.free()
			}
			if bud_after != 'none' {
				bud_after.free()
			}
		}
	}

	match op {
		'dlpack_v1_abi' {
			sz := '${sizeof(tensor.DLPackVersion)},${sizeof(tensor.DLDevice)},${sizeof(tensor.DLDataType)},${sizeof(tensor.DLTensor)},${sizeof(tensor.DLManagedTensorVersioned)}'
			moff := '${__offsetof(tensor.DLManagedTensorVersioned, version)},${__offsetof(tensor.DLManagedTensorVersioned, manager_ctx)},${__offsetof(tensor.DLManagedTensorVersioned, deleter)},${__offsetof(tensor.DLManagedTensorVersioned, flags)},${__offsetof(tensor.DLManagedTensorVersioned, dl_tensor)}'
			toff := '${__offsetof(tensor.DLTensor, data)},${__offsetof(tensor.DLTensor, device)},${__offsetof(tensor.DLTensor, ndim)},${__offsetof(tensor.DLTensor, dtype)},${__offsetof(tensor.DLTensor, shape)},${__offsetof(tensor.DLTensor, strides)},${__offsetof(tensor.DLTensor, byte_offset)}'
			mut lanes_err := ''
			if _ := tensor.dtype_from_dlpack(tensor.DLDataType{
				code:  tensor.dl_dtype_float
				bits:  64
				lanes: 2
			})
			{
			} else {
				lanes_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			mut dev_err := ''
			if _ := tensor.device_from_dlpack(tensor.DLDevice{
				device_type: 99
				device_id:   0
			})
			{
			} else {
				dev_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			text_out = 'sz=${sz}|moff=${moff}|toff=${toff}|lanes2=${lanes_err}|bad_dev=${dev_err}'
			unsafe {
				sz.free()
				moff.free()
				toff.free()
				lanes_err.free()
				dev_err.free()
			}
		}
		'dlpack_borrowed_roundtrip' {
			samples := decode_f64_samples_dlp(ctx.when_any(case_id, 'samples')!)!
			defer {
				unsafe { samples.free() }
			}
			mut t := tensor.from_slice[f64](samples, tensor.shape_1d(4)!, .row_major)!
			defer {
				t.destroy()
			}
			t_before_vals := [t.at_1d(0)!, t.at_1d(1)!, t.at_1d(2)!, t.at_1d(3)!]
			defer {
				unsafe { t_before_vals.free() }
			}
			t_before_str := fmt_f64_dlp(t_before_vals)
			defer {
				unsafe { t_before_str.free() }
			}
			t_addr_before := t.as_memory_view()!.address()!
			ten_before = 'valid=${t.is_valid()},addr=${t_addr_before},vals=${t_before_str}'
			fl := t.as_view()!.flip_axis(0)!
			cap_before = 'uncreated'
			mut cap := tensor.export_dlpack_borrowed[f64](fl)!
			cap_after = 'valid=${cap.is_valid()},flags=${cap.flags()}'
			cv := cap.as_view[f64]()!
			v_arr := [cv.at_1d(0)!, cv.at_1d(1)!, cv.at_1d(2)!, cv.at_1d(3)!]
			defer {
				unsafe { v_arr.free() }
			}
			v_str := fmt_f64_dlp(v_arr)
			defer {
				unsafe { v_str.free() }
			}
			mut cp := tensor.from_dlpack_copy[f64](&cap, .row_major)!
			defer {
				cp.destroy()
			}
			c_arr := [cp.at_1d(0)!, cp.at_1d(1)!, cp.at_1d(2)!, cp.at_1d(3)!]
			defer {
				unsafe { c_arr.free() }
			}
			c_str := fmt_f64_dlp(c_arr)
			defer {
				unsafe { c_str.free() }
			}
			text_out = 'flags=${cap.flags()}|owns=${cap.owns_data()}|view=${v_str}|copy=${c_str}'
			cap.destroy()
			t_after_vals := [t.at_1d(0)!, t.at_1d(1)!, t.at_1d(2)!, t.at_1d(3)!]
			defer {
				unsafe { t_after_vals.free() }
			}
			t_after_str := fmt_f64_dlp(t_after_vals)
			defer {
				unsafe { t_after_str.free() }
			}
			t_addr_after := t.as_memory_view()!.address()!
			ten_after = 'valid=${t.is_valid()},addr=${t_addr_after},vals=${t_after_str}'
			observed_writes << 'capsule'
		}
		'dlpack_into_owned_budget' {
			cnt := ctx.when_int(case_id, 'int_arg')!
			lim := u64(ctx.when_int(case_id, 'int_limit')!)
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
			mut t := tensor.aligned_zeros_with_budget[f64](tensor.shape_1d(cnt)!, .row_major,
				64, mut budget)!
			orig_addr := t.as_memory_view()!.address()!
			ten_before = 'valid=${t.is_valid()}'
			cap_before = 'uncreated'
			bud_before = '${budget.used()}'
			mut cap := tensor.into_dlpack[f64](mut t)!
			src_valid := t.is_valid()
			ten_after = 'valid=${src_valid}'
			cap_addr := cap.as_view[f64]()!.as_memory_view()!.address()!
			same_addr := orig_addr == cap_addr
			held_move := budget.used() > 0
			managed := cap.take_managed_ptr()!
			cap_after = 'valid=${cap.is_valid()},consumed=${cap.is_consumed()}'
			held_take := budget.used() > 0
			managed.deleter(managed)
			used_after := budget.used()
			bud_after = '${used_after}'
			text_out = 'same_addr=${same_addr}|src_valid=${src_valid}|held_after_move=${held_move}|held_after_take=${held_take}|used_after_deleter=${used_after}'
			observed_writes << 'tensor'
			observed_writes << 'capsule'
			observed_writes << 'budget'
		}
		'dlpack_single_consume' {
			vals := [1.0, 2.0]
			defer {
				unsafe { vals.free() }
			}
			mut t := tensor.from_slice[f64](vals, tensor.shape_1d(2)!, .row_major)!
			mut cap := tensor.into_dlpack[f64](mut t)!
			cap_before = 'valid=${cap.is_valid()},consumed=${cap.is_consumed()}'
			managed := cap.take_managed_ptr()!
			first_ok := voidptr(managed) != unsafe { nil }
			mut sec_err := ''
			mut sec_cat := ''
			if _ := cap.take_managed_ptr() {
			} else {
				sec_err = '${errors.code_of(err)}'
				sec_cat = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			cap.destroy()
			consumed_after := cap.is_consumed()
			cap_after = 'valid=${cap.is_valid()},consumed=${consumed_after}'
			managed.deleter(managed)
			text_out = 'first_ok=${first_ok}|second_err=${sec_err}|second_cat=${sec_cat}|consumed_after_destroy=${consumed_after}'
			unsafe {
				sec_err.free()
			}
			observed_writes << 'capsule'
		}
		'dlpack_consume_atomic' {
			vals := [1.0, 2.0]
			defer {
				unsafe { vals.free() }
			}
			mut t := tensor.from_slice[f64](vals, tensor.shape_1d(2)!, .row_major)!
			mut cap := tensor.into_dlpack[f64](mut t)!
			defer {
				cap.destroy()
			}
			cap_before = 'valid=${cap.is_valid()},consumed=${cap.is_consumed()}'
			if _ := tensor.consume_dlpack_copy[i64](mut cap, .row_major) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
			bool_out = cap.is_valid()
			bool_sec = cap.is_consumed()
			cap_after = 'valid=${bool_out},consumed=${bool_sec}'
		}
		'dlpack_foreign_neg_offset' {
			buf := decode_f64_samples_dlp(ctx.when_any(case_id, 'samples')!)!
			byte_off := u64(ctx.when_int(case_id, 'int_arg')!)
			shp := [i64(4)]
			str := [i64(-1)]
			defer {
				unsafe {
					buf.free()
					shp.free()
					str.free()
				}
			}
			m := tensor.DLManagedTensorVersioned{
				version:   tensor.DLPackVersion{
					major: 1
					minor: 0
				}
				dl_tensor: tensor.DLTensor{
					data:        voidptr(buf.data)
					device:      tensor.DLDevice{
						device_type: tensor.dl_device_cpu
						device_id:   0
					}
					ndim:        1
					dtype:       tensor.DLDataType{
						code:  tensor.dl_dtype_float
						bits:  64
						lanes: 1
					}
					shape:       unsafe { &i64(shp.data) }
					strides:     unsafe { &i64(str.data) }
					byte_offset: byte_off
				}
			}
			v := dlp_view_helper(&m, 4)!
			v_arr := [v.at_1d(0)!, v.at_1d(1)!, v.at_1d(2)!, v.at_1d(3)!]
			defer {
				unsafe { v_arr.free() }
			}
			text_out = fmt_f64_dlp(v_arr)
		}
		'dlpack_foreign_null_strides' {
			buf := decode_f64_samples_dlp(ctx.when_any(case_id, 'samples')!)!
			byte_off := u64(ctx.when_int(case_id, 'int_arg')!)
			shp := [i64(2), 3]
			defer {
				unsafe {
					buf.free()
					shp.free()
				}
			}
			m := tensor.DLManagedTensorVersioned{
				version:   tensor.DLPackVersion{
					major: 1
					minor: 0
				}
				dl_tensor: tensor.DLTensor{
					data:        voidptr(buf.data)
					device:      tensor.DLDevice{
						device_type: tensor.dl_device_cpu
						device_id:   0
					}
					ndim:        2
					dtype:       tensor.DLDataType{
						code:  tensor.dl_dtype_float
						bits:  64
						lanes: 1
					}
					shape:       unsafe { &i64(shp.data) }
					strides:     unsafe { nil }
					byte_offset: byte_off
				}
			}
			mut short_err := ''
			if _ := dlp_view_helper(&m, 6) {
			} else {
				short_err = '${errors.code_of(err)}'
				errors.destroy_error(err)
			}
			v := dlp_view_helper(&m, 7)!
			v_arr := [v.at_2d(0, 0)!, v.at_2d(0, 1)!, v.at_2d(0, 2)!, v.at_2d(1, 0)!, v.at_2d(1, 1)!,
				v.at_2d(1, 2)!]
			defer {
				unsafe { v_arr.free() }
			}
			ok7_str := fmt_f64_dlp(v_arr)
			defer {
				unsafe { ok7_str.free() }
			}
			text_out = 'short6=${short_err}|ok7=${ok7_str}|contig=${v.is_c_contiguous()}'
			unsafe { short_err.free() }
		}
		'dlpack_unaligned_offset' {
			byte_off := u64(ctx.when_int(case_id, 'int_arg')!)
			buf := [1.0, 2.0]
			shp := [i64(1)]
			defer {
				unsafe {
					buf.free()
					shp.free()
				}
			}
			m := tensor.DLManagedTensorVersioned{
				version:   tensor.DLPackVersion{
					major: 1
					minor: 0
				}
				dl_tensor: tensor.DLTensor{
					data:        voidptr(buf.data)
					device:      tensor.DLDevice{
						device_type: tensor.dl_device_cpu
						device_id:   0
					}
					ndim:        1
					dtype:       tensor.DLDataType{
						code:  tensor.dl_dtype_float
						bits:  64
						lanes: 1
					}
					shape:       unsafe { &i64(shp.data) }
					strides:     unsafe { nil }
					byte_offset: byte_off
				}
			}
			if _ := dlp_view_helper(&m, 2) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'dlpack_non_cpu' {
			buf := [1.0]
			shp := [i64(1)]
			defer {
				unsafe {
					buf.free()
					shp.free()
				}
			}
			m := tensor.DLManagedTensorVersioned{
				version:   tensor.DLPackVersion{
					major: 1
					minor: 0
				}
				dl_tensor: tensor.DLTensor{
					data:        voidptr(buf.data)
					device:      tensor.DLDevice{
						device_type: tensor.dl_device_cuda
						device_id:   0
					}
					ndim:        1
					dtype:       tensor.DLDataType{
						code:  tensor.dl_dtype_float
						bits:  64
						lanes: 1
					}
					shape:       unsafe { &i64(shp.data) }
					strides:     unsafe { nil }
					byte_offset: 0
				}
			}
			if _ := dlp_view_helper(&m, 1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		'dlpack_bad_version' {
			maj := u32(ctx.when_int(case_id, 'int_arg')!)
			buf := [1.0]
			shp := [i64(1)]
			defer {
				unsafe {
					buf.free()
					shp.free()
				}
			}
			m := tensor.DLManagedTensorVersioned{
				version:   tensor.DLPackVersion{
					major: maj
					minor: 0
				}
				dl_tensor: tensor.DLTensor{
					data:        voidptr(buf.data)
					device:      tensor.DLDevice{
						device_type: tensor.dl_device_cpu
						device_id:   0
					}
					ndim:        1
					dtype:       tensor.DLDataType{
						code:  tensor.dl_dtype_float
						bits:  64
						lanes: 1
					}
					shape:       unsafe { &i64(shp.data) }
					strides:     unsafe { nil }
					byte_offset: 0
				}
			}
			if _ := dlp_view_helper(&m, 1) {
			} else {
				ok = false
				err_code = '${errors.code_of(err)}'
				category = errors.code_name(errors.category_of(err))
				errors.destroy_error(err)
			}
		}
		else {
			return error('unsupported operation: ${op}')
		}
	}

	mut cap_f := map[string]json2.Any{}
	cap_f['before'] = json2.Any(cap_before)
	cap_f['after'] = json2.Any(cap_after)
	mut ten_f := map[string]json2.Any{}
	ten_f['before'] = json2.Any(ten_before)
	ten_f['after'] = json2.Any(ten_after)
	mut bud_f := map[string]json2.Any{}
	bud_f['before'] = json2.Any(bud_before)
	bud_f['after'] = json2.Any(bud_after)
	mut frame_map := map[string]json2.Any{}
	frame_map['capsule'] = json2.Any(cap_f)
	frame_map['tensor'] = json2.Any(ten_f)
	frame_map['budget'] = json2.Any(bud_f)
	frame_json := json2.Any(frame_map).json_str()
	defer {
		unsafe { frame_json.free() }
	}
	ctx.check_frame(case_id, frame_json)!

	mut obs_map := map[string]json2.Any{}
	obs_map['ok'] = json2.Any(ok)
	obs_map['error_code'] = json2.Any(err_code)
	obs_map['category'] = json2.Any(category)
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

fn test_tensor_dlpack_contract() ! {
	cases := [
		'dlpack-v1-abi-sizes-and-offsets',
		'dlpack-borrowed-readonly-and-negative-stride',
		'dlpack-into-owned-move-budget-lifecycle',
		'dlpack-single-consume-prevents-double-take',
		'dlpack-consume-copy-dtype-mismatch-atomic',
		'dlpack-foreign-negative-stride-with-byte-offset',
		'dlpack-foreign-null-strides-and-offset-bounds',
		'dlpack-unaligned-byte-offset-rejected',
		'dlpack-non-cpu-device-rejected',
		'dlpack-unsupported-major-version-rejected',
	]
	outcome := drift_v.run_drift_case(drift_v.RunOptions{
		contract: 'tensor-dlpack'
		test:     'tools.drift.tests.tensor_dlpack_drift_test#test_tensor_dlpack_contract'
		cases:    cases
	}, fn (mut ctx drift_v.DriftContext) ! {
		for cid in ctx.cases {
			run_tensor_dlpack_case(mut ctx, cid)!
		}
	})!
	assert outcome == 'passed'
}
