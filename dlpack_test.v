module tensor

import base.errors
import base.resources

fn test_dlpack_v1_abi_sizes_and_offsets() {
	assert sizeof(DLPackVersion) == 8
	assert sizeof(DLDevice) == 8
	assert sizeof(DLDataType) == 4
	assert sizeof(DLTensor) == 48
	assert sizeof(DLManagedTensorVersioned) == 80
	assert __offsetof(DLManagedTensorVersioned, version) == 0
	assert __offsetof(DLManagedTensorVersioned, manager_ctx) == 8
	assert __offsetof(DLManagedTensorVersioned, deleter) == 16
	assert __offsetof(DLManagedTensorVersioned, flags) == 24
	assert __offsetof(DLManagedTensorVersioned, dl_tensor) == 32
	assert __offsetof(DLTensor, data) == 0
	assert __offsetof(DLTensor, device) == 8
	assert __offsetof(DLTensor, ndim) == 16
	assert __offsetof(DLTensor, dtype) == 20
	assert __offsetof(DLTensor, shape) == 24
	assert __offsetof(DLTensor, strides) == 32
	assert __offsetof(DLTensor, byte_offset) == 40

	if _ := dtype_from_dlpack(DLDataType{ code: dl_dtype_float, bits: 64, lanes: 2 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	if _ := device_from_dlpack(DLDevice{ device_type: 99, device_id: 0 }) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_device
		errors.destroy_error(err)
	}
}

fn test_dlpack_borrowed_readonly_and_negative_stride() {
	vals := [10.0, 20.0, 30.0, 40.0]
	defer {
		unsafe { vals.free() }
	}
	mut t := from_slice[f64](vals, shape_1d(4)!, .row_major)!
	defer {
		t.destroy()
	}
	fl := t.as_view()!.flip_axis(0)!
	mut cap := export_dlpack_borrowed[f64](fl)!
	defer {
		cap.destroy()
	}
	assert cap.flags() == dlpack_flag_bitmask_read_only
	assert !cap.owns_data()
	cv := cap.as_view[f64]()!
	assert cv.at_1d(0)! == 40.0 && cv.at_1d(3)! == 10.0

	mut copied := from_dlpack_copy[f64](&cap, .row_major)!
	defer {
		copied.destroy()
	}
	assert copied.at_1d(0)! == 40.0 && copied.at_1d(3)! == 10.0
}

fn dlpack_view_helper(managed &DLManagedTensorVersioned, storage_elems i64) !TensorView[f64] {
	return unsafe { unsafe_view_from_dlpack[f64](managed, storage_elems) }
}

@[noinline]
fn export_and_hide_dlpack_ptr(mut budget resources.Budget, mask u64) !u64 {
	mut t := aligned_zeros_with_budget[f64](shape_1d(8)!, .row_major, 64, mut budget)!
	t.set_1d(0, 777.25)!
	mut cap := into_dlpack[f64](mut t)!
	managed := cap.take_managed_ptr()!
	return u64(voidptr(managed)) ^ mask
}

fn test_dlpack_boehm_gc_hidden_pointer_survival() {
	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(4096)
			hard: resources.finite_limit(4096)
		}
		max_active_leases: 8
	})!
	defer {
		budget.destroy()
	}
	mask := u64(0x5a5a5a5a5a5a5a5a)
	hidden := export_and_hide_dlpack_ptr(mut budget, mask)!
	assert budget.used() > 0
	$if gcboehm ? {
		mut scratch := u64(0)
		for iter in 0 .. 256 {
			mut junk := []u8{len: 4096, init: u8(0x41)}
			scratch += u64(junk[iter % 16])
		}
		assert scratch > 0
		gc_collect()
		gc_collect()
	}
	managed := unsafe { &DLManagedTensorVersioned(voidptr(hidden ^ mask)) }
	assert managed.version.major == dlpack_major_version
	assert managed.version.minor == dlpack_minor_version
	assert managed.dl_tensor.ndim == 1
	assert unsafe { managed.dl_tensor.shape[0] } == 8
	assert unsafe { managed.dl_tensor.strides[0] } == 1
	assert unsafe { &f64(managed.dl_tensor.data)[0] } == 777.25
	assert voidptr(managed.deleter) != unsafe { nil }
	managed.deleter(managed)
	assert budget.used() == 0
}

fn test_dlpack_into_owned_budget_and_gc_survival() {
	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(4096)
			hard: resources.finite_limit(4096)
		}
		max_active_leases: 8
	})!
	defer {
		budget.destroy()
	}
	mut t := aligned_zeros_with_budget[f64](shape_1d(8)!, .row_major, 64, mut budget)!
	t.set_1d(0, 123.5)!
	orig_addr := t.as_memory_view()!.address()!
	assert budget.used() > 0

	mut cap := into_dlpack[f64](mut t)!
	assert !t.is_valid()
	assert cap.owns_data()
	assert budget.used() > 0
	assert cap.as_view[f64]()!.as_memory_view()!.address()! == orig_addr

	managed := cap.take_managed_ptr()!
	assert cap.is_consumed()
	assert budget.used() > 0

	$if gcboehm ? {
		gc_collect()
	}
	assert unsafe { &f64(managed.dl_tensor.data)[0] } == 123.5

	// Single consumption enforcement
	if _ := cap.take_managed_ptr() {
		assert false
	} else {
		assert errors.code_of(err) == err_already_consumed
		assert errors.category_of(err) == .closed
		errors.destroy_error(err)
	}
	cap.destroy()
	assert cap.is_consumed()
	assert budget.used() > 0

	managed.deleter(managed)
	assert budget.used() == 0
}

fn test_dlpack_consume_copy_atomic_on_error() {
	vals := [1.0, 2.0, 3.0, 4.0]
	defer {
		unsafe { vals.free() }
	}
	mut t := from_slice[f64](vals, shape_1d(4)!, .row_major)!
	mut cap := into_dlpack[f64](mut t)!
	defer {
		cap.destroy()
	}
	if _ := consume_dlpack_copy[i64](mut cap, .row_major) {
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert cap.is_valid() && !cap.is_consumed()
	mut ok_t := consume_dlpack_copy[f64](mut cap, .row_major)!
	defer {
		ok_t.destroy()
	}
	assert !cap.is_valid()
	assert ok_t.at_1d(2)! == 3.0
}

fn foreign_custom_deleter(managed &DLManagedTensorVersioned) {
	if managed == unsafe { nil } {
		return
	}
	if managed.manager_ctx != unsafe { nil } {
		mut counter := unsafe { &int(managed.manager_ctx) }
		unsafe {
			(*counter)++
		}
	}
}

fn test_dlpack_foreign_imports_and_rejections() {
	// Negative stride + byte_offset
	buf := [0.0, 10.0, 20.0, 30.0]
	shp1 := [i64(4)]
	str1 := [i64(-1)]
	defer {
		unsafe {
			buf.free()
			shp1.free()
			str1.free()
		}
	}
	mut deleter_calls := 0
	m1 := DLManagedTensorVersioned{
		version:     DLPackVersion{
			major: 1
			minor: 0
		}
		manager_ctx: voidptr(&deleter_calls)
		deleter:     foreign_custom_deleter
		dl_tensor:   DLTensor{
			data:        voidptr(buf.data)
			device:      DLDevice{
				device_type: dl_device_cpu
				device_id:   0
			}
			ndim:        1
			dtype:       DLDataType{
				code:  dl_dtype_float
				bits:  64
				lanes: 1
			}
			shape:       unsafe { &i64(shp1.data) }
			strides:     unsafe { &i64(str1.data) }
			byte_offset: 24
		}
	}
	v1 := unsafe { unsafe_view_from_dlpack[f64](&m1, 4)! }
	assert v1.at_1d(0)! == 30.0 && v1.at_1d(3)! == 0.0

	mut adopted := unsafe { unsafe_adopt_dlpack(&m1, 4)! }
	adopted.destroy()
	adopted.destroy()
	assert deleter_calls == 1

	// Null strides + byte_offset bounds check
	buf2 := [99.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	shp2 := [i64(2), 3]
	defer {
		unsafe {
			buf2.free()
			shp2.free()
		}
	}
	m2 := DLManagedTensorVersioned{
		version:   DLPackVersion{
			major: 1
			minor: 0
		}
		dl_tensor: DLTensor{
			data:        voidptr(buf2.data)
			device:      DLDevice{
				device_type: dl_device_cpu
				device_id:   0
			}
			ndim:        2
			dtype:       DLDataType{
				code:  dl_dtype_float
				bits:  64
				lanes: 1
			}
			shape:       unsafe { &i64(shp2.data) }
			strides:     unsafe { nil }
			byte_offset: 8
		}
	}
	if _ := dlpack_view_helper(&m2, 6) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}
	v2 := dlpack_view_helper(&m2, 7)!
	assert v2.is_c_contiguous() && v2.at_2d(0, 0)! == 1.0 && v2.at_2d(1, 2)! == 6.0

	// Unaligned byte_offset
	mut m_bad := m2
	m_bad.dl_tensor.byte_offset = 3
	if _ := dlpack_view_helper(&m_bad, 7) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_alignment
		errors.destroy_error(err)
	}

	// Non-CPU device
	m_bad = m2
	m_bad.dl_tensor.device = DLDevice{
		device_type: dl_device_cuda
		device_id:   0
	}
	if _ := dlpack_view_helper(&m_bad, 7) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_device
		errors.destroy_error(err)
	}

	// Unsupported major version
	m_bad = m2
	m_bad.version = DLPackVersion{
		major: 2
		minor: 0
	}
	if _ := dlpack_view_helper(&m_bad, 7) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_version
		errors.destroy_error(err)
	}

	// Null data allowed on empty shape with byte_offset 0, rejected on scalar
	shp_emp := [i64(0), 3]
	defer {
		unsafe { shp_emp.free() }
	}
	m_emp := DLManagedTensorVersioned{
		version:   DLPackVersion{
			major: 1
			minor: 0
		}
		dl_tensor: DLTensor{
			data:        unsafe { nil }
			device:      DLDevice{
				device_type: dl_device_cpu
				device_id:   0
			}
			ndim:        2
			dtype:       DLDataType{
				code:  dl_dtype_float
				bits:  64
				lanes: 1
			}
			shape:       unsafe { &i64(shp_emp.data) }
			strides:     unsafe { nil }
			byte_offset: 0
		}
	}
	v_emp := unsafe { unsafe_view_from_dlpack[f64](&m_emp, 0)! }
	assert v_emp.is_empty()

	m_sc := DLManagedTensorVersioned{
		version:   DLPackVersion{
			major: 1
			minor: 0
		}
		dl_tensor: DLTensor{
			data:        unsafe { nil }
			device:      DLDevice{
				device_type: dl_device_cpu
				device_id:   0
			}
			ndim:        0
			dtype:       DLDataType{
				code:  dl_dtype_float
				bits:  64
				lanes: 1
			}
			shape:       unsafe { nil }
			strides:     unsafe { nil }
			byte_offset: 0
		}
	}
	if _ := dlpack_view_helper(&m_sc, 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}
}
