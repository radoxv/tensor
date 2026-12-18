module tensor

import base.errors
import base.resources
import memory

fn test_tensor_version_and_dtype_device() {
	assert version == '0.2.1'
	assert dtype_of[f64]()! == .f64
	assert dtype_of[f32]()! == .f32
	assert dtype_of[i64]()! == .i64
	assert dtype_of[i32]()! == .i32
	assert dtype_of[i16]()! == .i16
	assert dtype_of[i8]()! == .i8
	assert dtype_of[u64]()! == .u64
	assert dtype_of[u32]()! == .u32
	assert dtype_of[u16]()! == .u16
	assert dtype_of[u8]()! == .u8
	assert dtype_of[bool]()! == .boolean
	if _ := dtype_of[string]() {
		assert false
	} else {
		assert errors.code_of(err) == err_dtype_mismatch
		errors.destroy_error(err)
	}
	assert DType.f64.byte_size()! == 8
	assert DType.f32.byte_size()! == 4
	assert DType.i16.byte_size()! == 2
	assert DType.boolean.byte_size()! == 1
	assert DType.f64.is_float() && !DType.f64.is_integer()
	assert DType.i8.is_signed_int() && DType.i8.is_integer()
	assert DType.u8.is_unsigned_int() && DType.u8.is_integer()
	if _ := DType.unset.byte_size() {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
	cpu := cpu_device()
	assert cpu.is_valid() && cpu.is_cpu()
	if _ := new_device(.cpu, 1) {
		assert false
	} else {
		assert errors.code_of(err) == err_unsupported_device
		errors.destroy_error(err)
	}
	if _ := new_device(.unset, 0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_policy
		errors.destroy_error(err)
	}
}

fn test_shape_construction_boundaries_and_overflow() {
	sc := scalar_shape()
	assert sc.is_valid() && sc.is_scalar() && sc.rank() == 0 && sc.numel() == 1 && !sc.is_empty()

	z := Shape{}
	assert !z.is_valid() && z.is_empty() && z.rank() == 0 && z.numel() == 0
	if _ := z.dim(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	// Order-independent negative dim check even with 0 or overflow dims
	neg_first := [i64(0), max_i64, -1]
	defer {
		unsafe { neg_first.free() }
	}
	if _ := new_shape_i64(neg_first) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_shape
		errors.destroy_error(err)
	}

	// Empty shape with huge other dims -> valid empty (count = 0)
	empty_huge := [i64(0), max_i64, max_i64]
	defer {
		unsafe { empty_huge.free() }
	}
	es := new_shape_i64(empty_huge)!
	assert es.is_valid() && es.is_empty() && es.numel() == 0 && es.rank() == 3

	// Non-empty overflow
	ov_dims := [i64(10000000000), i64(10000000000)]
	defer {
		unsafe { ov_dims.free() }
	}
	if _ := new_shape_i64(ov_dims) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// Rank > max_rank
	mut r17 := []int{len: 17, init: 1}
	defer {
		unsafe { r17.free() }
	}
	if _ := new_shape(r17) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_shape
		errors.destroy_error(err)
	}
}

fn test_shape_broadcast_squeeze_unsqueeze() {
	a := shape_3d(2, 1, 4)!
	b := shape_2d(3, 4)!
	bc := a.broadcast(b)!
	assert bc.equals(shape_3d(2, 3, 4)!)

	// Zero-dim broadcast
	za := shape_2d(0, 1)!
	zb := shape_2d(1, 4)!
	zbc := za.broadcast(zb)!
	assert zbc.equals(shape_2d(0, 4)!) && zbc.is_empty()

	// Incompatible broadcast
	ia := shape_2d(2, 3)!
	ib := shape_2d(4, 3)!
	if _ := ia.broadcast(ib) {
		assert false
	} else {
		assert errors.code_of(err) == err_incompatible_broadcast
		errors.destroy_error(err)
	}

	// Squeeze & unsqueeze
	sq := a.squeeze(1)!
	assert sq.equals(shape_2d(2, 4)!)
	if _ := a.squeeze(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_shape
		errors.destroy_error(err)
	}
	unsq := sq.unsqueeze(1)!
	assert unsq.equals(a)
}

fn test_layout_negative_strides_flip_slice_reshape_and_overlap() {
	s1 := shape_1d(4)!
	l1 := contiguous_layout(s1, .row_major)!
	fl := l1.flip_axis(0)!
	assert !fl.is_c_contiguous()
	assert fl.min_offset()! == 0
	assert fl.max_offset()! == 3
	assert fl.offset_of_1d(0)! == 3
	assert fl.offset_of_1d(3)! == 0
	if _ := fl.offset_of_1d(4) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}

	// Length-1 axis with min_i64 stride must not overflow on flip or bounds check
	s_one := shape_1d(1)!
	min_s := [min_i64]
	defer {
		unsafe { min_s.free() }
	}
	l_min := from_shape_strides(s_one, min_s, 0, 1)!
	l_min_fl := l_min.flip_axis(0)!
	assert l_min_fl.offset_of_1d(0)! == 0

	// Slice axis
	s2 := shape_2d(2, 3)!
	l2 := contiguous_layout(s2, .row_major)!
	sl := l2.slice_axis(1, 0, 3, 2)!
	assert sl.shape().equals(shape_2d(2, 2)!)
	assert sl.offset_of_2d(1, 1)! == 5

	// Reshape view: coalesced vs non-contiguous
	r_ok := l2.reshape_view(shape_2d(3, 2)!)!
	assert r_ok.is_c_contiguous()
	tr := l2.transpose_2d()!
	if _ := tr.reshape_view(shape_1d(6)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_non_contiguous
		errors.destroy_error(err)
	}

	// Internal overlap: broadcast (stride 0) and non-hierarchical ([3, 2], strides [2, 3])
	bcast_s := [i64(0), 1]
	defer {
		unsafe { bcast_s.free() }
	}
	l_bcast := from_shape_strides(shape_2d(2, 2)!, bcast_s, 0, 2)!
	assert l_bcast.has_internal_overlap()

	noninj_s := [i64(2), 3]
	defer {
		unsafe { noninj_s.free() }
	}
	l_noninj := from_shape_strides(shape_2d(3, 2)!, noninj_s, 0, 8)!
	assert l_noninj.has_internal_overlap()
	assert !fl.has_internal_overlap()
}

fn test_tensor_lifecycle_aligned_budget_and_copy_overlap() {
	// Scalar & empty
	mut sc_t := full[f64](scalar_shape(), 42.0, .row_major)!
	defer {
		sc_t.destroy()
	}
	assert sc_t.rank() == 0 && sc_t.numel() == 1
	sc_idx := []int{}
	assert sc_t.at(sc_idx)! == 42.0

	mut emp_t := zeros[f64](shape_2d(0, 4)!, .row_major)!
	defer {
		emp_t.destroy()
	}
	assert emp_t.is_valid() && emp_t.is_empty() && emp_t.numel() == 0

	// Aligned
	mut al := aligned_zeros[f64](shape_1d(8)!, .row_major, 64)!
	assert al.alignment() == 64
	mv := al.as_memory_view()!
	assert mv.address()! % 64 == 0
	al.destroy()
	al.destroy() // idempotent
	if _ := al.at_1d(0) {
		assert false
	} else {
		assert errors.code_of(err) == err_uninitialized
		errors.destroy_error(err)
	}

	if _ := aligned_zeros[f64](shape_1d(4)!, .row_major, 3) {
		assert false
	} else {
		assert errors.code_of(err) == err_invalid_alignment
		errors.destroy_error(err)
	}

	// Budget
	mut budget := resources.new_budget(resources.BudgetOptions{
		limits:            resources.Limits{
			soft: resources.finite_limit(64)
			hard: resources.finite_limit(64)
		}
		max_active_leases: 8
	})!
	defer {
		budget.destroy()
	}
	if _ := zeros_with_budget[f64](shape_1d(16)!, .row_major, mut budget) {
		assert false
	} else {
		assert errors.code_of(err) == err_limit_exceeded
		assert errors.category_of(err) == .limit_exceeded
		errors.destroy_error(err)
	}
	assert budget.used() == 0

	// Cross-view overlap forbid_overlap atomic
	vals := [10.0, 20.0, 30.0, 40.0]
	defer {
		unsafe { vals.free() }
	}
	mut t := from_slice[f64](vals, shape_1d(4)!, .row_major)!
	defer {
		t.destroy()
	}
	tv := t.as_view()!
	mut tmv := t.as_mut_view()!
	if _ := tv.copy_into(mut tmv, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	assert t.at_1d(0)! == 10.0 && t.at_1d(3)! == 40.0

	// MutView rejects internal overlap
	mut mbuf := memory.buffer[f64](8)!
	defer {
		mbuf.destroy()
	}
	mmv := mbuf.as_mut_view()!
	noninj_s := [i64(2), 3]
	defer {
		unsafe { noninj_s.free() }
	}
	l_noninj := from_shape_strides(shape_2d(3, 2)!, noninj_s, 0, 8)!
	if _ := mut_view_from_memory[f64](mmv, l_noninj) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
}

fn test_empty_layout_slice_and_flip_involution() {
	s := shape_2d(0, 5)!
	lay := contiguous_layout(s, .row_major)!
	assert lay.is_empty() && lay.offset() == 0 && lay.buffer_len() == 0

	sl := lay.slice_axis(1, 2, 5, 1)!
	assert sl.is_empty()
	assert sl.shape().dim(0)! == 0 && sl.shape().dim(1)! == 3
	assert sl.offset() == 0

	fl := lay.flip_axis(1)!
	assert fl.is_empty()
	assert fl.stride(1)! == -1
	fl2 := fl.flip_axis(1)!
	assert fl2.equals(lay)

	mut et := zeros[f64](s, .row_major)!
	defer {
		et.destroy()
	}
	ev := et.as_view()!
	ev_sl := ev.slice_axis(1, 2, 5, 1)!
	ev_fl := ev_sl.flip_axis(1)!
	assert ev_fl.is_empty() && ev_fl.shape().dim(1)! == 3
}

fn test_signed_stride_reshape_coalescing_with_singleton_min_i64() {
	// Countergreen discriminating case: shape [2, 1, 6], strides [10, min_i64, -1], offset 5, buf_len 16.
	// Reshaping to [2, 3, 2] must coalesce across singleton min_i64 stride and produce exact offsets.
	shp := shape_3d(2, 1, 6)!
	strides := [i64(10), min_i64, i64(-1)]
	defer {
		unsafe { strides.free() }
	}
	lay := from_shape_strides(shp, strides, 5, 16)!
	r_ok := lay.reshape_view(shape_3d(2, 3, 2)!)!
	assert r_ok.stride(0)! == 10
	assert r_ok.stride(1)! == -2
	assert r_ok.stride(2)! == -1
	expected := [i64(5), 4, 3, 2, 1, 0, 15, 14, 13, 12, 11, 10]
	defer {
		unsafe { expected.free() }
	}
	mut k := 0
	for i := i64(0); i < 2; i++ {
		for j := i64(0); j < 3; j++ {
			for m := i64(0); m < 2; m++ {
				assert r_ok.offset_of_3d(i, j, m)! == expected[k]
				k++
			}
		}
	}
	// Reshaping to [3, 4] crosses the non-contiguous gap between chunks -> must fail 66007.
	if _ := lay.reshape_view(shape_2d(3, 4)!) {
		assert false
	} else {
		assert errors.code_of(err) == err_non_contiguous
		errors.destroy_error(err)
	}
}

fn test_copy_into_aliased_different_base_pointers_allow_overlap() {
	// Countergreen regression: whole-buffer view at offset 1 and shifted sub-buffer view at offset 0
	// describe the exact same physical elements; allow_overlap must treat as safe no-op without vmemcpy UB.
	mut buf := memory.buffer[f64](5)!
	defer {
		buf.destroy()
	}
	for i in 0 .. 5 {
		buf.set(i, f64(i + 10))!
	}
	full_v := buf.as_view()!
	s1 := [i64(1)]
	defer {
		unsafe { s1.free() }
	}
	lay_off1 := from_shape_strides(shape_1d(3)!, s1, 1, 5)!
	src_v := view_from_memory[f64](full_v, lay_off1)!
	sub_mv := buf.mut_view(1, 4)!
	lay_off0 := contiguous_layout(shape_1d(3)!, .row_major)!
	mut dst_mv := mut_view_from_memory[f64](sub_mv, lay_off0)!
	assert views_overlap(src_v, dst_mv.as_view()!)
	// forbid_overlap must still reject before shortcut
	if _ := src_v.copy_into(mut dst_mv, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overlap_denied
		errors.destroy_error(err)
	}
	// allow_overlap succeeds safely as exact-address no-op
	copied := src_v.copy_into(mut dst_mv, .allow_overlap)!
	assert copied == 3
	assert buf.at(1)! == 11.0 && buf.at(2)! == 12.0 && buf.at(3)! == 13.0
}

fn test_layout_empty_outer_stride_slice_len1_and_offset_of_bounds() {
	// Outer huge dim after zero dim has tiny exact strides ([2, 1, 1] / [1, 1, 2]) and must not overflow.
	s_rm := shape_3d(max_i64, 2, 0)!
	l_rm := contiguous_layout(s_rm, .row_major)!
	assert l_rm.is_empty() && l_rm.stride(0)! == 2 && l_rm.stride(1)! == 1 && l_rm.stride(2)! == 1

	s_cm := shape_3d(0, 2, max_i64)!
	l_cm := contiguous_layout(s_cm, .col_major)!
	assert l_cm.is_empty() && l_cm.stride(0)! == 1 && l_cm.stride(1)! == 1 && l_cm.stride(2)! == 2

	// reshape_view into empty shape with huge outer dim must also succeed.
	l_emp := contiguous_layout(shape_1d(0)!, .row_major)!
	l_resh := l_emp.reshape_view(s_rm)!
	assert l_resh.is_empty() && l_resh.stride(0)! == 2 && l_resh.stride(1)! == 1
		&& l_resh.stride(2)! == 1

	// Genuine suffix overflow ([0, max_i64, max_i64] row_major) must still fail with err_overflow.
	s_suf := shape_3d(0, max_i64, max_i64)!
	if _ := contiguous_layout(s_suf, .row_major) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// offset_of must check all axis bounds before multiplying earlier axes (consistent with offset_of_3d).
	oob_idx := [int(max_i64 - 1), 1, 0]
	defer {
		unsafe { oob_idx.free() }
	}
	if _ := l_rm.offset_of(oob_idx) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}
	if _ := l_rm.offset_of_3d(max_i64 - 1, 1, 0) {
		assert false
	} else {
		assert errors.code_of(err) == err_out_of_bounds
		errors.destroy_error(err)
	}

	// Slicing to length 1 on an axis with extreme stride must not spuriously overflow and retains stride.
	min_s := [min_i64]
	defer {
		unsafe { min_s.free() }
	}
	l_min := from_shape_strides(shape_1d(1)!, min_s, 0, 1)!
	l_min_sl := l_min.slice_axis(0, 0, 1, 2)!
	assert l_min_sl.shape().dim(0)! == 1 && l_min_sl.offset_of_1d(0)! == 0
		&& l_min_sl.stride(0)! == min_i64

	// Slicing or flipping an empty layout with caller-supplied extreme stride must not spuriously overflow.
	emp_ext_s := [i64(1), max_i64]
	emp_min_s := [i64(1), min_i64]
	defer {
		unsafe {
			emp_ext_s.free()
			emp_min_s.free()
		}
	}
	l_emp_ext := from_shape_strides(shape_2d(0, 4)!, emp_ext_s, 0, 0)!
	l_emp_sl := l_emp_ext.slice_axis(1, 0, 4, 2)!
	assert l_emp_sl.is_empty() && l_emp_sl.shape().dim(1)! == 2
		&& l_emp_sl.stride(1)! == max_i64
	l_emp_min := from_shape_strides(shape_2d(0, 4)!, emp_min_s, 0, 0)!
	l_emp_fl := l_emp_min.flip_axis(1)!
	assert l_emp_fl.is_empty() && l_emp_fl.stride(1)! == min_i64 && l_emp_fl.flip_axis(1)!.equals(l_emp_min)
}

fn test_views_overlap_and_check_overlap_u64_overflow_fail_closed() {
	mut buf := [1.0, 2.0, 3.0, 4.0]
	str_huge := [max_i64 - 1]
	str_one := [i64(1)]
	defer {
		unsafe {
			buf.free()
			str_huge.free()
			str_one.free()
		}
	}
	lay_huge := from_shape_strides(shape_1d(2)!, str_huge, 0, max_i64)!
	v_huge := TensorView[f64]{
		ptr:    unsafe { &f64(buf.data) }
		layout: lay_huge
		dev:    cpu_device()
		dt:     .f64
		align:  memory.align_of[f64]()
		valid:  true
	}
	lay_norm := contiguous_layout(shape_1d(2)!, .row_major)!
	v_norm := TensorView[f64]{
		ptr:    unsafe { &f64(buf.data) }
		layout: lay_norm
		dev:    cpu_device()
		dt:     .f64
		align:  memory.align_of[f64]()
		valid:  true
	}
	// u64(max_off + 1) * sizeof(f64) overflows u64 -> views_overlap MUST fail closed (true), symmetric & asymmetric.
	assert views_overlap(v_huge, v_huge)
	assert views_overlap(v_norm, v_huge)
	assert views_overlap(v_huge, v_norm)

	mut mv_huge := TensorMutView[f64]{
		ptr:    unsafe { &f64(buf.data) }
		layout: lay_huge
		dev:    cpu_device()
		dt:     .f64
		align:  memory.align_of[f64]()
		valid:  true
	}
	if _ := check_tensor_overlap(mv_huge, v_huge, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	if _ := check_tensor_overlap(mv_huge, v_norm, .forbid_overlap) {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	// as_memory_view and as_memory_mut_view must reject both offset-multiply wrap and end-address wrap.
	lay_off_wrap := from_shape_strides(shape_1d(1)!, str_one, i64(u64(1) << 61), max_i64)!
	v_off_wrap := TensorView[f64]{
		ptr:    unsafe { &f64(buf.data) }
		layout: lay_off_wrap
		dev:    cpu_device()
		dt:     .f64
		align:  memory.align_of[f64]()
		valid:  true
	}
	if _ := v_off_wrap.as_memory_view() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	mut mv_off_wrap := TensorMutView[f64]{
		ptr:    unsafe { &f64(buf.data) }
		layout: lay_off_wrap
		dev:    cpu_device()
		dt:     .f64
		align:  memory.align_of[f64]()
		valid:  true
	}
	if _ := mv_off_wrap.as_memory_mut_view() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}

	lay_end_wrap := contiguous_layout(shape_1d(1)!, .row_major)!
	top_ptr := unsafe { &f64(voidptr(max_u64 - u64(7))) }
	v_end_wrap := TensorView[f64]{
		ptr:    top_ptr
		layout: lay_end_wrap
		dev:    cpu_device()
		dt:     .f64
		align:  memory.align_of[f64]()
		valid:  true
	}
	if _ := v_end_wrap.as_memory_view() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
	mut mv_end_wrap := TensorMutView[f64]{
		ptr:    top_ptr
		layout: lay_end_wrap
		dev:    cpu_device()
		dt:     .f64
		align:  memory.align_of[f64]()
		valid:  true
	}
	if _ := mv_end_wrap.as_memory_mut_view() {
		assert false
	} else {
		assert errors.code_of(err) == err_overflow
		errors.destroy_error(err)
	}
}

struct TensorTsanArg {
mut:
	tensor_ptr voidptr = unsafe { nil }
	worker_id  int
	ok         bool
	sum        f64
}

fn tensor_tsan_worker(raw voidptr) bool {
	mut arg := unsafe { &TensorTsanArg(raw) }
	t := unsafe { &Tensor[f64](arg.tensor_ptr) }
	v := t.as_view() or {
		errors.destroy_error(err)
		return false
	}
	mut acc := 0.0
	for iter := 0; iter < 64; iter++ {
		s := sum_f64(v, .strict, .reject) or {
			errors.destroy_error(err)
			return false
		}
		acc += s
	}
	arg.sum = acc
	arg.ok = true
	return true
}

fn test_concurrent_tensor_view_reads_tsan() {
	vals := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
	defer {
		unsafe { vals.free() }
	}
	shp := shape_1d(8) or {
		errors.destroy_error(err)
		assert false
		return
	}
	mut t := &Tensor[f64]{}
	unsafe {
		*t = from_slice[f64](vals, shp, .row_major) or {
			free(t)
			errors.destroy_error(err)
			assert false
			return
		}
	}
	defer {
		t.destroy()
		unsafe { free(t) }
	}
	worker_count := 4
	mut args := []TensorTsanArg{len: worker_count, cap: worker_count}
	defer {
		unsafe { args.free() }
	}
	for i := 0; i < worker_count; i++ {
		args[i] = TensorTsanArg{
			tensor_ptr: voidptr(t)
			worker_id:  i
		}
	}
	mut threads := []thread bool{cap: worker_count}
	for i := 0; i < worker_count; i++ {
		threads << spawn tensor_tsan_worker(voidptr(unsafe { &args[i] }))
	}
	mut results := threads.wait()
	defer {
		unsafe {
			threads.free()
			results.free()
		}
	}
	assert results.len == worker_count
	for i := 0; i < worker_count; i++ {
		assert results[i] && args[i].ok && args[i].sum == 36.0 * 64.0
	}
}
