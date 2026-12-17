module tensor

import base.errors
import memory

// TensorView is a non-owning read-only strided view over typed tensor elements (0 heap allocations).
// Zero value TensorView[T]{} is invalid (is_valid() == false) and fails closed.
// Has no destroy() method; invalidated immediately when backing storage is destroyed or moved.
pub struct TensorView[T] {
	ptr    &T = unsafe { nil }
	layout TensorLayout
	dev    Device
	dt     DType
	align  u64
	valid  bool
}

// TensorMutView is a non-owning exclusive-by-contract mutable strided view (0 heap allocations).
// Rejects internally overlapping layouts (has_internal_overlap() == true) with err_overlap_denied.
// Zero value TensorMutView[T]{} is invalid (is_valid() == false) and fails closed.
pub struct TensorMutView[T] {
mut:
	ptr    &T = unsafe { nil }
	layout TensorLayout
	dev    Device
	dt     DType
	align  u64
	valid  bool
}

// view_from_memory constructs a read-only TensorView[T] over a validated memory.View[T] and TensorLayout.
pub fn view_from_memory[T](v memory.View[T], layout TensorLayout) !TensorView[T] {
	dt := dtype_of[T]()!
	if !v.is_valid() || !layout.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized memory view or layout')
	}
	if layout.buffer_len() > i64(v.len()) {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'layout buffer_len exceeds memory view length')
	}
	if !layout.is_empty() {
		max_off := layout.max_offset()!
		if max_off >= i64(v.len()) {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'layout max_offset exceeds memory view length')
		}
	}
	raw := unsafe { v.raw_ptr() }
	return TensorView[T]{
		ptr:    if v.len() == 0 { unsafe { nil } } else { unsafe { &T(raw) } }
		layout: layout
		dev:    cpu_device()
		dt:     dt
		align:  v.alignment()
		valid:  true
	}
}

// mut_view_from_memory constructs a mutable TensorMutView[T] over memory.MutView[T] and non-overlapping layout.
pub fn mut_view_from_memory[T](mv memory.MutView[T], layout TensorLayout) !TensorMutView[T] {
	dt := dtype_of[T]()!
	if !mv.is_valid() || !layout.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable memory view or layout')
	}
	if layout.buffer_len() > i64(mv.len()) {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'layout buffer_len exceeds mutable view length')
	}
	if !layout.is_empty() {
		max_off := layout.max_offset()!
		if max_off >= i64(mv.len()) {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'layout max_offset exceeds mutable view length')
		}
	}
	if layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'mutable view layout has internal overlap')
	}
	mut mv_copy := mv
	raw := unsafe { mv_copy.raw_mut_ptr() }
	return TensorMutView[T]{
		ptr:    if mv.len() == 0 { unsafe { nil } } else { unsafe { &T(raw) } }
		layout: layout
		dev:    cpu_device()
		dt:     dt
		align:  mv.alignment()
		valid:  true
	}
}

// reshape_view_memory creates a zero-copy contiguous TensorView[T] interpreting v as shape in order.
pub fn reshape_view_memory[T](v memory.View[T], shape Shape, order MemoryOrder) !TensorView[T] {
	_ = dtype_of[T]()!
	if !v.is_valid() || !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized memory view or shape')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	if u64(v.len()) != shape.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'memory view length does not match shape numel')
	}
	layout := contiguous_layout(shape, order)!
	return view_from_memory[T](v, layout)
}

// reshape_view_slice creates a zero-copy TensorView[T] over data interpreted as shape in order.
// Safety contract: caller must ensure data remains live and un-reallocated while the view is used.
pub fn reshape_view_slice[T](data []T, shape Shape, order MemoryOrder) !TensorView[T] {
	dt := dtype_of[T]()!
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	if u64(data.len) != shape.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'slice length does not match shape numel')
	}
	layout := contiguous_layout(shape, order)!
	return TensorView[T]{
		ptr:    if data.len == 0 { unsafe { nil } } else { unsafe { &T(data.data) } }
		layout: layout
		dev:    cpu_device()
		dt:     dt
		align:  memory.align_of[T]()
		valid:  true
	}
}

// mut_view_from_slice creates a zero-copy TensorMutView[T] over mutable slice data as shape in order.
// Safety contract: caller must ensure exclusive access and liveness of data while the view is used.
pub fn mut_view_from_slice[T](mut data []T, shape Shape, order MemoryOrder) !TensorMutView[T] {
	dt := dtype_of[T]()!
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	if u64(data.len) != shape.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'slice length does not match shape numel')
	}
	layout := contiguous_layout(shape, order)!
	return TensorMutView[T]{
		ptr:    if data.len == 0 { unsafe { nil } } else { unsafe { &T(data.data) } }
		layout: layout
		dev:    cpu_device()
		dt:     dt
		align:  memory.align_of[T]()
		valid:  true
	}
}

// is_valid reports whether v references a valid layout and backing span.
pub fn (v TensorView[T]) is_valid() bool {
	return v.valid && v.layout.is_valid()
}

// shape returns the Shape of v.
pub fn (v TensorView[T]) shape() Shape {
	return if v.valid { v.layout.shape() } else { Shape{} }
}

// layout returns the TensorLayout of v.
pub fn (v TensorView[T]) layout() TensorLayout {
	return if v.valid { v.layout } else { TensorLayout{} }
}

// dtype returns the DType of v.
pub fn (v TensorView[T]) dtype() DType {
	return if v.valid { v.dt } else { .unset }
}

// device returns the Device of v.
pub fn (v TensorView[T]) device() Device {
	return if v.valid { v.dev } else { Device{} }
}

// rank returns the rank of v.
pub fn (v TensorView[T]) rank() int {
	return if v.valid { v.layout.rank() } else { 0 }
}

// numel returns the logical element count of v.
pub fn (v TensorView[T]) numel() u64 {
	return if v.valid { v.layout.numel() } else { 0 }
}

// is_empty reports whether v is invalid or has zero elements.
pub fn (v TensorView[T]) is_empty() bool {
	return !v.valid || v.layout.is_empty()
}

// is_c_contiguous reports whether v is compact row-major C-contiguous.
pub fn (v TensorView[T]) is_c_contiguous() bool {
	return v.valid && v.layout.is_c_contiguous()
}

// is_f_contiguous reports whether v is compact column-major F-contiguous.
pub fn (v TensorView[T]) is_f_contiguous() bool {
	return v.valid && v.layout.is_f_contiguous()
}

// has_internal_overlap reports whether v's layout may alias distinct logical indices.
pub fn (v TensorView[T]) has_internal_overlap() bool {
	return !v.valid || v.layout.has_internal_overlap()
}

fn c_order_advance(shp Shape, mut coords [16]i64) bool {
	for i := shp.ndim - 1; i >= 0; i-- {
		coords[i]++
		if coords[i] < shp.raw_dim(i) {
			return true
		}
		coords[i] = 0
	}
	return false
}

fn layout_offset_coords(l TensorLayout, coords [16]i64) i64 {
	mut acc := l.off
	for i := 0; i < l.shp.ndim; i++ {
		acc += coords[i] * l.raw_stride(i)
	}
	return acc
}

fn checked_eff_addr[T](ptr &T, off i64) !u64 {
	if off < 0 {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'negative element offset')
	}
	byte_off := memory.checked_mul_u64(u64(off), u64(sizeof(T))) or {
		return translate_memory_error(err)
	}
	return memory.checked_add_u64(u64(ptr), byte_off) or { return translate_memory_error(err) }
}

fn checked_byte_span[T](ptr &T, min_off i64, max_off i64) !(u64, u64) {
	if min_off < 0 || max_off < min_off {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'invalid layout offset span')
	}
	elem_sz := u64(sizeof(T))
	start_off := memory.checked_mul_u64(u64(min_off), elem_sz) or {
		return translate_memory_error(err)
	}
	end_elems := memory.checked_add_u64(u64(max_off), u64(1)) or {
		return translate_memory_error(err)
	}
	end_off := memory.checked_mul_u64(end_elems, elem_sz) or {
		return translate_memory_error(err)
	}
	start := memory.checked_add_u64(u64(ptr), start_off) or {
		return translate_memory_error(err)
	}
	end := memory.checked_add_u64(u64(ptr), end_off) or {
		return translate_memory_error(err)
	}
	return start, end
}

// views_overlap reports whether two validated CPU TensorView[T] values overlap in physical memory.
// Returns false for empty or invalid views (0 heap allocations; safe under -gc none without narrow Result).
pub fn views_overlap[T](a TensorView[T], b TensorView[T]) bool {
	if !a.is_valid() || !b.is_valid() || a.is_empty() || b.is_empty() {
		return false
	}
	a_min := a.layout.min_offset() or {
		errors.destroy_error(err)
		return true
	}
	a_max := a.layout.max_offset() or {
		errors.destroy_error(err)
		return true
	}
	b_min := b.layout.min_offset() or {
		errors.destroy_error(err)
		return true
	}
	b_max := b.layout.max_offset() or {
		errors.destroy_error(err)
		return true
	}
	a_start, a_end := checked_byte_span[T](a.ptr, a_min, a_max) or {
		errors.destroy_error(err)
		return true
	}
	b_start, b_end := checked_byte_span[T](b.ptr, b_min, b_max) or {
		errors.destroy_error(err)
		return true
	}
	return a_start < b_end && b_start < a_end
}

fn check_tensor_overlap[T](dst TensorMutView[T], src TensorView[T], policy memory.AliasPolicy) ! {
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if dst.is_empty() || src.is_empty() {
		return
	}
	d_min := dst.layout.min_offset()!
	d_max := dst.layout.max_offset()!
	s_min := src.layout.min_offset()!
	s_max := src.layout.max_offset()!
	d_start, d_end := checked_byte_span[T](dst.ptr, d_min, d_max)!
	s_start, s_end := checked_byte_span[T](src.ptr, s_min, s_max)!
	overlaps := d_start < s_end && s_start < d_end
	if !overlaps {
		return
	}
	if policy == .forbid_overlap {
		return errors.new_literal(err_overlap_denied, .conflict, 'overlapping views denied by policy')
	}
	if !dst.shape().equals(src.shape()) || src.layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'non-identical overlapping views denied even under allow_overlap')
	}
	d_eff := checked_eff_addr[T](dst.ptr, dst.layout.off)!
	s_eff := checked_eff_addr[T](src.ptr, src.layout.off)!
	if d_eff != s_eff {
		return errors.new_literal(err_overlap_denied, .conflict, 'shifted overlapping views denied even under allow_overlap')
	}
	for i := 0; i < dst.layout.shp.ndim; i++ {
		if dst.layout.shp.raw_dim(i) <= 1 {
			continue
		}
		if dst.layout.raw_stride(i) != src.layout.raw_stride(i) {
			return errors.new_literal(err_overlap_denied, .conflict, 'stride-mismatched overlapping views denied even under allow_overlap')
		}
	}
}

// at reads the element at multi-index indices.
pub fn (v TensorView[T]) at(indices []int) !T {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot read non-CPU view element')
	}
	off := v.layout.offset_of(indices)!
	return unsafe { v.ptr[off] }
}

// at_1d reads the element of a 1D view at i0 without slice allocation.
pub fn (v TensorView[T]) at_1d(i0 i64) !T {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot read non-CPU view element')
	}
	off := v.layout.offset_of_1d(i0)!
	return unsafe { v.ptr[off] }
}

// at_2d reads the element of a 2D view at (i0, i1) without slice allocation.
pub fn (v TensorView[T]) at_2d(i0 i64, i1 i64) !T {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot read non-CPU view element')
	}
	off := v.layout.offset_of_2d(i0, i1)!
	return unsafe { v.ptr[off] }
}

// at_3d reads the element of a 3D view at (i0, i1, i2) without slice allocation.
pub fn (v TensorView[T]) at_3d(i0 i64, i1 i64, i2 i64) !T {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot read non-CPU view element')
	}
	off := v.layout.offset_of_3d(i0, i1, i2)!
	return unsafe { v.ptr[off] }
}

// reshape_view returns a zero-copy reshaped view, failing with err_non_contiguous if impossible.
pub fn (v TensorView[T]) reshape_view(target Shape) !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	new_layout := v.layout.reshape_view(target)!
	return TensorView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// reshape_copy explicitly allocates and copies v into a contiguous owned Tensor[T] of target shape.
pub fn (v TensorView[T]) reshape_copy(target Shape, order MemoryOrder) !Tensor[T] {
	if !v.is_valid() || !target.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view or target shape')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot copy non-CPU view')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	if v.numel() != target.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'reshape_copy element count mismatch')
	}
	mut out := zeros[T](target, order)!
	if v.is_empty() {
		return out
	}
	mut ok := false
	defer {
		if !ok {
			out.destroy()
		}
	}
	mut src_coords := [16]i64{}
	mut dst_coords := [16]i64{}
	mut mv := out.buf.as_mut_view() or { return translate_memory_error(err) }
	dst_ptr := unsafe { &T(mv.raw_mut_ptr()) }
	for {
		s_off := layout_offset_coords(v.layout, src_coords)
		d_off := layout_offset_coords(out.layout, dst_coords)
		unsafe {
			dst_ptr[d_off] = v.ptr[s_off]
		}
		if !c_order_advance(v.layout.shp, mut src_coords) {
			break
		}
		c_order_advance(out.layout.shp, mut dst_coords)
	}
	ok = true
	return out
}

// transpose returns a zero-copy view with axes permuted by axes.
pub fn (v TensorView[T]) transpose(axes []int) !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	new_layout := v.layout.transpose(axes)!
	return TensorView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// transpose_2d returns a zero-copy transposed view of a rank-2 view.
pub fn (v TensorView[T]) transpose_2d() !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	new_layout := v.layout.transpose_2d()!
	return TensorView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// swap_axes returns a zero-copy view with axes a and b swapped.
pub fn (v TensorView[T]) swap_axes(a int, b int) !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	new_layout := v.layout.swap_axes(a, b)!
	return TensorView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// slice_axis returns a zero-copy strided slice along axis over [start, end) with step >= 1.
pub fn (v TensorView[T]) slice_axis(axis int, start i64, end i64, step i64) !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	new_layout := v.layout.slice_axis(axis, start, end, step)!
	return TensorView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// flip_axis returns a zero-copy reversed view along axis using negative strides.
pub fn (v TensorView[T]) flip_axis(axis int) !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	new_layout := v.layout.flip_axis(axis)!
	return TensorView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// broadcast_to returns a zero-copy broadcasted view matching target shape.
pub fn (v TensorView[T]) broadcast_to(target Shape) !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	new_layout := v.layout.broadcast_to(target)!
	return TensorView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// as_memory_view exposes a contiguous C-order TensorView[T] as a zero-copy memory.View[T].
// Fails with err_non_contiguous if v is not C-contiguous or err_unsupported_device if non-CPU.
pub fn (v TensorView[T]) as_memory_view() !memory.View[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view cannot expose host memory.View')
	}
	if !v.layout.is_c_contiguous() {
		return errors.new_literal(err_non_contiguous, .invalid_input, 'view is not C-contiguous')
	}
	if v.is_empty() {
		return unsafe { memory.unsafe_view_from_ptr[T](nil, 0, memory.align_of[T]()) } or {
			return translate_memory_error(err)
		}
	}
	n := v.numel()
	if n > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'view length exceeds max_int')
	}
	eff_addr := checked_eff_addr[T](v.ptr, v.layout.off)!
	span_bytes := memory.checked_mul_u64(n, u64(sizeof(T))) or {
		return translate_memory_error(err)
	}
	_ = memory.checked_add_u64(eff_addr, span_bytes) or { return translate_memory_error(err) }
	return unsafe {
		memory.unsafe_view_from_ptr[T](voidptr(eff_addr), int(n), memory.align_of[T]())
	} or { return translate_memory_error(err) }
}

// clone materializes v into a newly owned contiguous Tensor[T] in order.
pub fn (v TensorView[T]) clone(order MemoryOrder) !Tensor[T] {
	return v.reshape_copy(v.shape(), order)
}

// copy_into copies all elements from v into dst enforcing memory.AliasPolicy and error atomicity.
pub fn (v TensorView[T]) copy_into(mut dst TensorMutView[T], policy memory.AliasPolicy) !u64 {
	if !v.is_valid() || !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	if policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset alias policy')
	}
	if !v.dev.is_cpu() || !dst.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view copy unsupported')
	}
	if !v.shape().equals(dst.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'copy_into shape mismatch')
	}
	check_tensor_overlap(dst, v, policy)!
	if v.is_empty() {
		return 0
	}
	if v.is_c_contiguous() && dst.is_c_contiguous() {
		s_eff := checked_eff_addr[T](v.ptr, v.layout.off)!
		d_eff := checked_eff_addr[T](dst.ptr, dst.layout.off)!
		if d_eff == s_eff {
			return v.numel()
		}
		n_bytes := memory.checked_mul_u64(v.numel(), u64(sizeof(T))) or {
			return translate_memory_error(err)
		}
		if n_bytes <= u64(max_int) {
			s_ptr := unsafe { &u8(voidptr(s_eff)) }
			d_ptr := unsafe { &u8(voidptr(d_eff)) }
			unsafe { vmemcpy(d_ptr, s_ptr, int(n_bytes)) }
			return v.numel()
		}
	}
	mut coords := [16]i64{}
	for {
		s_off := layout_offset_coords(v.layout, coords)
		d_off := layout_offset_coords(dst.layout, coords)
		unsafe {
			dst.ptr[d_off] = v.ptr[s_off]
		}
		if !c_order_advance(v.layout.shp, mut coords) {
			break
		}
	}
	return v.numel()
}

// is_valid reports whether v references a valid non-overlapping mutable span.
pub fn (v TensorMutView[T]) is_valid() bool {
	return v.valid && v.layout.is_valid()
}

// shape returns the Shape of v.
pub fn (v TensorMutView[T]) shape() Shape {
	return if v.valid { v.layout.shape() } else { Shape{} }
}

// layout returns the TensorLayout of v.
pub fn (v TensorMutView[T]) layout() TensorLayout {
	return if v.valid { v.layout } else { TensorLayout{} }
}

// dtype returns the DType of v.
pub fn (v TensorMutView[T]) dtype() DType {
	return if v.valid { v.dt } else { .unset }
}

// device returns the Device of v.
pub fn (v TensorMutView[T]) device() Device {
	return if v.valid { v.dev } else { Device{} }
}

// rank returns the rank of v.
pub fn (v TensorMutView[T]) rank() int {
	return if v.valid { v.layout.rank() } else { 0 }
}

// numel returns the logical element count of v.
pub fn (v TensorMutView[T]) numel() u64 {
	return if v.valid { v.layout.numel() } else { 0 }
}

// is_empty reports whether v is invalid or empty.
pub fn (v TensorMutView[T]) is_empty() bool {
	return !v.valid || v.layout.is_empty()
}

// is_c_contiguous reports whether v is compact row-major C-contiguous.
pub fn (v TensorMutView[T]) is_c_contiguous() bool {
	return v.valid && v.layout.is_c_contiguous()
}

// is_f_contiguous reports whether v is compact column-major F-contiguous.
pub fn (v TensorMutView[T]) is_f_contiguous() bool {
	return v.valid && v.layout.is_f_contiguous()
}

// as_view converts v to a read-only TensorView[T] over the same span.
pub fn (v TensorMutView[T]) as_view() !TensorView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	return TensorView[T]{
		ptr:    v.ptr
		layout: v.layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// at reads the element at multi-index indices.
pub fn (v TensorMutView[T]) at(indices []int) !T {
	ro := v.as_view()!
	return ro.at(indices)
}

// at_1d reads the element of a 1D mutable view at i0.
pub fn (v TensorMutView[T]) at_1d(i0 i64) !T {
	ro := v.as_view()!
	return ro.at_1d(i0)
}

// at_2d reads the element of a 2D mutable view at (i0, i1).
pub fn (v TensorMutView[T]) at_2d(i0 i64, i1 i64) !T {
	ro := v.as_view()!
	return ro.at_2d(i0, i1)
}

// at_3d reads the element of a 3D mutable view at (i0, i1, i2).
pub fn (v TensorMutView[T]) at_3d(i0 i64, i1 i64, i2 i64) !T {
	ro := v.as_view()!
	return ro.at_3d(i0, i1, i2)
}

// set writes value at multi-index indices; state unchanged on error.
pub fn (mut v TensorMutView[T]) set(indices []int, value T) ! {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot write non-CPU mutable view')
	}
	off := v.layout.offset_of(indices)!
	unsafe {
		v.ptr[off] = value
	}
}

// set_1d writes value at i0 in a 1D mutable view.
pub fn (mut v TensorMutView[T]) set_1d(i0 i64, value T) ! {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot write non-CPU mutable view')
	}
	off := v.layout.offset_of_1d(i0)!
	unsafe {
		v.ptr[off] = value
	}
}

// set_2d writes value at (i0, i1) in a 2D mutable view.
pub fn (mut v TensorMutView[T]) set_2d(i0 i64, i1 i64, value T) ! {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot write non-CPU mutable view')
	}
	off := v.layout.offset_of_2d(i0, i1)!
	unsafe {
		v.ptr[off] = value
	}
}

// set_3d writes value at (i0, i1, i2) in a 3D mutable view.
pub fn (mut v TensorMutView[T]) set_3d(i0 i64, i1 i64, i2 i64, value T) ! {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot write non-CPU mutable view')
	}
	off := v.layout.offset_of_3d(i0, i1, i2)!
	unsafe {
		v.ptr[off] = value
	}
}

// fill overwrites every element in v with value.
pub fn (mut v TensorMutView[T]) fill(value T) ! {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'cannot write non-CPU mutable view')
	}
	if v.is_empty() {
		return
	}
	mut coords := [16]i64{}
	for {
		off := layout_offset_coords(v.layout, coords)
		unsafe {
			v.ptr[off] = value
		}
		if !c_order_advance(v.layout.shp, mut coords) {
			break
		}
	}
}

// reshape_view_mut returns a zero-copy reshaped mutable view, failing closed if non-contiguous.
pub fn (mut v TensorMutView[T]) reshape_view_mut(target Shape) !TensorMutView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	new_layout := v.layout.reshape_view(target)!
	if new_layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'mutable view layout has internal overlap')
	}
	return TensorMutView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// transpose_mut returns a zero-copy transposed mutable view.
pub fn (mut v TensorMutView[T]) transpose_mut(axes []int) !TensorMutView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	new_layout := v.layout.transpose(axes)!
	if new_layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'mutable view layout has internal overlap')
	}
	return TensorMutView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// transpose_2d_mut returns a zero-copy transposed 2D mutable view.
pub fn (mut v TensorMutView[T]) transpose_2d_mut() !TensorMutView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	new_layout := v.layout.transpose_2d()!
	if new_layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'mutable view layout has internal overlap')
	}
	return TensorMutView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// swap_axes_mut returns a zero-copy mutable view with axes a and b swapped.
pub fn (mut v TensorMutView[T]) swap_axes_mut(a int, b int) !TensorMutView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	new_layout := v.layout.swap_axes(a, b)!
	if new_layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'mutable view layout has internal overlap')
	}
	return TensorMutView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// slice_axis_mut returns a zero-copy strided mutable subview along axis.
pub fn (mut v TensorMutView[T]) slice_axis_mut(axis int, start i64, end i64, step i64) !TensorMutView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	new_layout := v.layout.slice_axis(axis, start, end, step)!
	if new_layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'mutable view layout has internal overlap')
	}
	return TensorMutView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// flip_axis_mut returns a zero-copy reversed mutable view along axis.
pub fn (mut v TensorMutView[T]) flip_axis_mut(axis int) !TensorMutView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	new_layout := v.layout.flip_axis(axis)!
	if new_layout.has_internal_overlap() {
		return errors.new_literal(err_overlap_denied, .conflict, 'mutable view layout has internal overlap')
	}
	return TensorMutView[T]{
		ptr:    v.ptr
		layout: new_layout
		dev:    v.dev
		dt:     v.dt
		align:  v.align
		valid:  true
	}
}

// as_memory_mut_view exposes a contiguous C-order TensorMutView[T] as a zero-copy memory.MutView[T].
pub fn (mut v TensorMutView[T]) as_memory_mut_view() !memory.MutView[T] {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized mutable view')
	}
	if !v.dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU view cannot expose host memory.MutView')
	}
	if !v.layout.is_c_contiguous() {
		return errors.new_literal(err_non_contiguous, .invalid_input, 'mutable view is not C-contiguous')
	}
	if v.is_empty() {
		return unsafe { memory.unsafe_mut_view_from_ptr[T](nil, 0, memory.align_of[T]()) } or {
			return translate_memory_error(err)
		}
	}
	n := v.numel()
	if n > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'mutable view length exceeds max_int')
	}
	eff_addr := checked_eff_addr[T](v.ptr, v.layout.off)!
	span_bytes := memory.checked_mul_u64(n, u64(sizeof(T))) or {
		return translate_memory_error(err)
	}
	_ = memory.checked_add_u64(eff_addr, span_bytes) or { return translate_memory_error(err) }
	return unsafe {
		memory.unsafe_mut_view_from_ptr[T](voidptr(eff_addr), int(n), memory.align_of[T]())
	} or { return translate_memory_error(err) }
}

// copy_from copies all elements of src into v enforcing memory.AliasPolicy and error atomicity.
pub fn (mut v TensorMutView[T]) copy_from(src TensorView[T], policy memory.AliasPolicy) !u64 {
	return src.copy_into(mut v, policy)
}
