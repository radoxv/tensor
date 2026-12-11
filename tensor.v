// Module tensor is the root Phase-06 typed tensor module of the radoxv V6 ecosystem.
// Owns DType, Device, Shape, checked signed-stride TensorLayout, non-owning
// TensorView[T]/TensorMutView[T], single-owner Tensor[T] backed by memory.Buffer[T],
// DLPack v1.0 C-ABI interoperability, and strided numeric ops delegating to kernels.
module tensor

import base.errors
import base.resources
import memory

// version is the current library release version matching v.mod.
pub const version = '0.1.0'

// max_rank is the maximum tensor rank stored inline in Shape and TensorLayout.
pub const max_rank = 16

// Local stable error codes for root module tensor (66000..66099).
pub const err_invalid_policy = 66001
pub const err_invalid_shape = 66002
pub const err_overflow = 66003
pub const err_incompatible_broadcast = 66004
pub const err_invalid_axis = 66005
pub const err_out_of_bounds = 66006
pub const err_non_contiguous = 66007
pub const err_uninitialized = 66008
pub const err_overlap_denied = 66009
pub const err_shape_mismatch = 66010
pub const err_dtype_mismatch = 66011
pub const err_unsupported_device = 66012
pub const err_nan_or_inf = 66013
pub const err_allocation_failed = 66014
pub const err_limit_exceeded = 66015
pub const err_already_consumed = 66016
pub const err_invalid_alignment = 66017
pub const err_unsupported_version = 66018

// DType identifies the scalar element type of a tensor. Zero value .unset fails closed.
pub enum DType {
	unset
	f64
	f32
	i64
	i32
	i16
	i8
	u64
	u32
	u16
	u8
	boolean
}

// DeviceType identifies the execution/memory device class (DLPack v1.0 aligned).
// Zero value .unset fails closed. Non-CPU kinds are metadata descriptors only in v0.1.0.
pub enum DeviceType {
	unset
	cpu
	cuda
	cuda_host
	opencl
	vulkan
	metal
	rocm
	webgpu
}

// Device pairs a validated DeviceType with a non-negative device identifier.
// Zero value Device{} is invalid (is_valid() == false).
pub struct Device {
pub:
	kind DeviceType
	id   i32
}

// MemoryOrder selects contiguous element traversal layout. Zero value .unset fails closed.
pub enum MemoryOrder {
	unset
	row_major
	col_major
}

// dtype_of maps a supported V scalar type T to its DType, failing closed on unsupported T.
pub fn dtype_of[T]() !DType {
	$if T is f64 {
		return .f64
	} $else $if T is f32 {
		return .f32
	} $else $if T is i64 {
		return .i64
	} $else $if T is i32 {
		return .i32
	} $else $if T is i16 {
		return .i16
	} $else $if T is i8 {
		return .i8
	} $else $if T is u64 {
		return .u64
	} $else $if T is u32 {
		return .u32
	} $else $if T is u16 {
		return .u16
	} $else $if T is u8 {
		return .u8
	} $else $if T is bool {
		return .boolean
	} $else {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'unsupported tensor element type')
	}
}

// is_valid reports whether d is a concrete DType (not .unset).
pub fn (d DType) is_valid() bool {
	return d != .unset
}

// byte_size returns the element size in bytes, failing closed on .unset.
pub fn (d DType) byte_size() !u64 {
	return match d {
		.unset { errors.new_literal(err_invalid_policy, .invalid_input, 'unset dtype') }
		.f64, .i64, .u64 { u64(8) }
		.f32, .i32, .u32 { u64(4) }
		.i16, .u16 { u64(2) }
		.i8, .u8, .boolean { u64(1) }
	}
}

// is_float reports whether d is an IEEE-754 floating-point type.
pub fn (d DType) is_float() bool {
	return d == .f64 || d == .f32
}

// is_signed_int reports whether d is a signed integer type.
pub fn (d DType) is_signed_int() bool {
	return d == .i64 || d == .i32 || d == .i16 || d == .i8
}

// is_unsigned_int reports whether d is an unsigned integer type.
pub fn (d DType) is_unsigned_int() bool {
	return d == .u64 || d == .u32 || d == .u16 || d == .u8
}

// is_integer reports whether d is a signed or unsigned integer type.
pub fn (d DType) is_integer() bool {
	return d.is_signed_int() || d.is_unsigned_int()
}

// cpu_device returns the canonical host CPU device descriptor (kind: .cpu, id: 0).
pub fn cpu_device() Device {
	return Device{
		kind: .cpu
		id:   0
	}
}

// new_device constructs a validated Device descriptor.
// Fails closed on .unset, negative id, or non-zero id for .cpu.
pub fn new_device(kind DeviceType, id i32) !Device {
	if kind == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset device type')
	}
	if id < 0 || (kind == .cpu && id != 0) {
		return errors.new_literal(err_unsupported_device, .unsupported, 'invalid device id')
	}
	return Device{
		kind: kind
		id:   id
	}
}

// is_valid reports whether d represents a valid Device descriptor.
pub fn (d Device) is_valid() bool {
	if d.kind == .unset || d.id < 0 {
		return false
	}
	if d.kind == .cpu && d.id != 0 {
		return false
	}
	return true
}

// is_cpu reports whether d is the host CPU device (kind: .cpu, id: 0).
pub fn (d Device) is_cpu() bool {
	return d.kind == .cpu && d.id == 0
}

// equals reports whether d and other are both valid and identical.
pub fn (d Device) equals(other Device) bool {
	return d.is_valid() && other.is_valid() && d.kind == other.kind && d.id == other.id
}

// Tensor is a single-owner typed N-dimensional container backed by memory.Buffer[T].
// Zero value Tensor[T]{} is invalid (is_valid() == false) and fails closed.
// Call destroy() idempotently on the single owner under -gc none.
pub struct Tensor[T] {
mut:
	buf     memory.Buffer[T]
	has_buf bool
	layout  TensorLayout
	dev     Device
	dt      DType
	align   u64
	valid   bool
}

fn alloc_tensor_unbudgeted[T](shape Shape, order MemoryOrder, align u64, custom_align bool) !Tensor[T] {
	dt := dtype_of[T]()!
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	nat := memory.align_of[T]()
	if !memory.is_power_of_two(align) || align < nat || align > memory.max_alignment {
		return errors.new_literal(err_invalid_alignment, .invalid_input, 'invalid tensor alignment')
	}
	layout := contiguous_layout(shape, order)!
	n := shape.numel()
	if n == 0 {
		return Tensor[T]{
			has_buf: false
			layout:  layout
			dev:     cpu_device()
			dt:      dt
			align:   align
			valid:   true
		}
	}
	if n > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tensor element count exceeds max_int')
	}
	payload := memory.checked_mul_u64(n, u64(sizeof(T))) or {
		return translate_memory_error(err)
	}
	total := memory.checked_add_u64(payload, align - 1) or {
		return translate_memory_error(err)
	}
	if total > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tensor byte span exceeds max_int')
	}
	mut buf := memory.Buffer[T]{}
	if custom_align {
		mut abuf := memory.aligned[T](int(n), align) or { return translate_memory_error(err) }
		buf = abuf.into_buffer() or {
			abuf.destroy()
			return translate_memory_error(err)
		}
	} else {
		buf = memory.buffer[T](int(n)) or { return translate_memory_error(err) }
	}
	return Tensor[T]{
		buf:     buf
		has_buf: true
		layout:  layout
		dev:     cpu_device()
		dt:      dt
		align:   buf.alignment()
		valid:   true
	}
}

fn alloc_tensor_budgeted[T](shape Shape, order MemoryOrder, align u64, custom_align bool, mut budget resources.Budget) !Tensor[T] {
	dt := dtype_of[T]()!
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	nat := memory.align_of[T]()
	if !memory.is_power_of_two(align) || align < nat || align > memory.max_alignment {
		return errors.new_literal(err_invalid_alignment, .invalid_input, 'invalid tensor alignment')
	}
	layout := contiguous_layout(shape, order)!
	n := shape.numel()
	if n == 0 {
		return Tensor[T]{
			has_buf: false
			layout:  layout
			dev:     cpu_device()
			dt:      dt
			align:   align
			valid:   true
		}
	}
	if n > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tensor element count exceeds max_int')
	}
	payload := memory.checked_mul_u64(n, u64(sizeof(T))) or {
		return translate_memory_error(err)
	}
	total := memory.checked_add_u64(payload, align - 1) or {
		return translate_memory_error(err)
	}
	if total > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'tensor byte span exceeds max_int')
	}
	mut buf := memory.Buffer[T]{}
	if custom_align {
		mut abuf := memory.aligned_with_budget[T](int(n), align, mut budget) or {
			return translate_memory_error(err)
		}
		buf = abuf.into_buffer() or {
			abuf.destroy()
			return translate_memory_error(err)
		}
	} else {
		buf = memory.buffer_with_budget[T](int(n), mut budget) or {
			return translate_memory_error(err)
		}
	}
	return Tensor[T]{
		buf:     buf
		has_buf: true
		layout:  layout
		dev:     cpu_device()
		dt:      dt
		align:   buf.alignment()
		valid:   true
	}
}

// zeros allocates a zero-initialized contiguous Tensor[T] on CPU in the requested MemoryOrder.
// Supports rank-0 scalars (numel == 1) and zero-sized shapes (numel == 0, 0 heap allocation).
pub fn zeros[T](shape Shape, order MemoryOrder) !Tensor[T] {
	return alloc_tensor_unbudgeted[T](shape, order, memory.align_of[T](), false)
}

// zeros_with_budget allocates a zero-initialized Tensor[T] reserving its backing footprint from budget.
pub fn zeros_with_budget[T](shape Shape, order MemoryOrder, mut budget resources.Budget) !Tensor[T] {
	return alloc_tensor_budgeted[T](shape, order, memory.align_of[T](), false, mut budget)
}

// aligned_zeros allocates a zero-initialized Tensor[T] whose backing storage is aligned to power-of-two align.
pub fn aligned_zeros[T](shape Shape, order MemoryOrder, align u64) !Tensor[T] {
	return alloc_tensor_unbudgeted[T](shape, order, align, true)
}

// aligned_zeros_with_budget allocates an aligned zero-initialized Tensor[T] charged to budget.
pub fn aligned_zeros_with_budget[T](shape Shape, order MemoryOrder, align u64, mut budget resources.Budget) !Tensor[T] {
	return alloc_tensor_budgeted[T](shape, order, align, true, mut budget)
}

// full allocates a contiguous Tensor[T] filled with value in the requested MemoryOrder.
pub fn full[T](shape Shape, value T, order MemoryOrder) !Tensor[T] {
	mut t := zeros[T](shape, order)!
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	if t.has_buf {
		t.buf.fill(value) or { return translate_memory_error(err) }
	}
	ok = true
	return t
}

// from_slice copies data (traversed in logical C-order) into a newly owned Tensor[T] of shape and order.
// Fails with err_shape_mismatch if u64(data.len) != shape.numel().
pub fn from_slice[T](data []T, shape Shape, order MemoryOrder) !Tensor[T] {
	_ = dtype_of[T]()!
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	if u64(data.len) != shape.numel() {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'slice length does not match shape numel')
	}
	mut t := zeros[T](shape, order)!
	if t.numel() == 0 {
		return t
	}
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	if order == .row_major {
		n_bytes := shape.numel() * u64(sizeof(T))
		mut mv := t.buf.as_mut_view() or { return translate_memory_error(err) }
		dst_ptr := unsafe { mv.raw_mut_ptr() }
		unsafe { vmemcpy(dst_ptr, data.data, int(n_bytes)) }
	} else {
		mut coords := [16]i64{}
		mut flat := 0
		mut mv := t.buf.as_mut_view() or { return translate_memory_error(err) }
		dst_ptr := unsafe { &T(mv.raw_mut_ptr()) }
		for {
			d_off := layout_offset_coords(t.layout, coords)
			unsafe {
				dst_ptr[d_off] = data[flat]
			}
			flat++
			if !c_order_advance(shape, mut coords) {
				break
			}
		}
	}
	ok = true
	return t
}

// destroy releases owned backing memory and any budget lease idempotently under -gc none.
pub fn (mut t Tensor[T]) destroy() {
	if t.has_buf {
		t.buf.destroy()
	}
	t = Tensor[T]{}
}

// is_valid reports whether t owns a live validated tensor.
pub fn (t &Tensor[T]) is_valid() bool {
	return t.valid && t.layout.is_valid()
}

// shape returns the tensor Shape (invalid Shape{} if t is uninitialized).
pub fn (t &Tensor[T]) shape() Shape {
	return if t.valid { t.layout.shape() } else { Shape{} }
}

// layout returns the tensor TensorLayout (invalid TensorLayout{} if t is uninitialized).
pub fn (t &Tensor[T]) layout() TensorLayout {
	return if t.valid { t.layout } else { TensorLayout{} }
}

// dtype returns the tensor DType (.unset if uninitialized).
pub fn (t &Tensor[T]) dtype() DType {
	return if t.valid { t.dt } else { .unset }
}

// device returns the tensor Device (invalid Device{} if uninitialized).
pub fn (t &Tensor[T]) device() Device {
	return if t.valid { t.dev } else { Device{} }
}

// rank returns the number of dimensions (0 if uninitialized or scalar).
pub fn (t &Tensor[T]) rank() int {
	return if t.valid { t.layout.rank() } else { 0 }
}

// numel returns the logical element count (0 if uninitialized or empty).
pub fn (t &Tensor[T]) numel() u64 {
	return if t.valid { t.layout.numel() } else { 0 }
}

// is_empty reports whether t is uninitialized or has zero elements.
pub fn (t &Tensor[T]) is_empty() bool {
	return !t.valid || t.layout.is_empty()
}

// is_c_contiguous reports whether t is stored in compact row-major C order.
pub fn (t &Tensor[T]) is_c_contiguous() bool {
	return t.valid && t.layout.is_c_contiguous()
}

// is_f_contiguous reports whether t is stored in compact column-major Fortran order.
pub fn (t &Tensor[T]) is_f_contiguous() bool {
	return t.valid && t.layout.is_f_contiguous()
}

// alignment returns the guaranteed backing alignment in bytes (0 if uninitialized).
pub fn (t &Tensor[T]) alignment() u64 {
	return if t.valid { t.align } else { 0 }
}

// size_bytes returns the logical payload size in bytes (0 if uninitialized or empty).
pub fn (t &Tensor[T]) size_bytes() u64 {
	return if t.valid { t.layout.numel() * u64(sizeof(T)) } else { 0 }
}

// at returns the element at multi-index indices.
pub fn (t &Tensor[T]) at(indices []int) !T {
	v := t.as_view()!
	return v.at(indices)
}

// at_1d returns the element of a 1D tensor at i0 without slice allocation.
pub fn (t &Tensor[T]) at_1d(i0 i64) !T {
	v := t.as_view()!
	return v.at_1d(i0)
}

// at_2d returns the element of a 2D tensor at (i0, i1) without slice allocation.
pub fn (t &Tensor[T]) at_2d(i0 i64, i1 i64) !T {
	v := t.as_view()!
	return v.at_2d(i0, i1)
}

// at_3d returns the element of a 3D tensor at (i0, i1, i2) without slice allocation.
pub fn (t &Tensor[T]) at_3d(i0 i64, i1 i64, i2 i64) !T {
	v := t.as_view()!
	return v.at_3d(i0, i1, i2)
}

// set updates the element at multi-index indices; state unchanged on error.
pub fn (mut t Tensor[T]) set(indices []int, value T) ! {
	mut mv := t.as_mut_view()!
	mv.set(indices, value)!
}

// set_1d updates the element of a 1D tensor at i0 without slice allocation.
pub fn (mut t Tensor[T]) set_1d(i0 i64, value T) ! {
	mut mv := t.as_mut_view()!
	mv.set_1d(i0, value)!
}

// set_2d updates the element of a 2D tensor at (i0, i1) without slice allocation.
pub fn (mut t Tensor[T]) set_2d(i0 i64, i1 i64, value T) ! {
	mut mv := t.as_mut_view()!
	mv.set_2d(i0, i1, value)!
}

// set_3d updates the element of a 3D tensor at (i0, i1, i2) without slice allocation.
pub fn (mut t Tensor[T]) set_3d(i0 i64, i1 i64, i2 i64, value T) ! {
	mut mv := t.as_mut_view()!
	mv.set_3d(i0, i1, i2, value)!
}

// fill overwrites every element in t with value.
pub fn (mut t Tensor[T]) fill(value T) ! {
	if !t.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor')
	}
	if t.has_buf {
		t.buf.fill(value) or { return translate_memory_error(err) }
	}
}

// as_view returns a non-owning read-only TensorView[T] over t (0 heap allocations).
pub fn (t &Tensor[T]) as_view() !TensorView[T] {
	if !t.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor')
	}
	mut ptr := unsafe { &T(nil) }
	if t.has_buf {
		addr := t.buf.address() or { return translate_memory_error(err) }
		ptr = unsafe { &T(voidptr(addr)) }
	}
	return TensorView[T]{
		ptr:    ptr
		layout: t.layout
		dev:    t.dev
		dt:     t.dt
		align:  t.align
		valid:  true
	}
}

// as_mut_view returns a non-owning mutable TensorMutView[T] over t (0 heap allocations).
pub fn (mut t Tensor[T]) as_mut_view() !TensorMutView[T] {
	if !t.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor')
	}
	mut ptr := unsafe { &T(nil) }
	if t.has_buf {
		addr := t.buf.address() or { return translate_memory_error(err) }
		ptr = unsafe { &T(voidptr(addr)) }
	}
	return TensorMutView[T]{
		ptr:    ptr
		layout: t.layout
		dev:    t.dev
		dt:     t.dt
		align:  t.align
		valid:  true
	}
}

// as_memory_view returns a contiguous read-only memory.View[T] when t is C-contiguous.
pub fn (t &Tensor[T]) as_memory_view() !memory.View[T] {
	v := t.as_view()!
	return v.as_memory_view()
}

// as_memory_mut_view returns a contiguous mutable memory.MutView[T] when t is C-contiguous.
pub fn (mut t Tensor[T]) as_memory_mut_view() !memory.MutView[T] {
	mut mv := t.as_mut_view()!
	return mv.as_memory_mut_view()
}

// reshape_view returns a zero-copy reshaped TensorView[T], failing with err_non_contiguous if impossible.
pub fn (t &Tensor[T]) reshape_view(target Shape) !TensorView[T] {
	v := t.as_view()!
	return v.reshape_view(target)
}

// reshape_copy explicitly allocates and copies t into a contiguous Tensor[T] with target shape and order.
pub fn (t &Tensor[T]) reshape_copy(target Shape, order MemoryOrder) !Tensor[T] {
	v := t.as_view()!
	return v.reshape_copy(target, order)
}

// transpose returns a zero-copy view with axes permuted by axes.
pub fn (t &Tensor[T]) transpose(axes []int) !TensorView[T] {
	v := t.as_view()!
	return v.transpose(axes)
}

// transpose_2d returns a zero-copy transposed view of a rank-2 tensor.
pub fn (t &Tensor[T]) transpose_2d() !TensorView[T] {
	v := t.as_view()!
	return v.transpose_2d()
}

// clone allocates an independent owned copy of t in the requested MemoryOrder.
pub fn (t &Tensor[T]) clone(order MemoryOrder) !Tensor[T] {
	v := t.as_view()!
	return v.clone(order)
}

// copy_into copies all logical elements of t into dst enforcing memory.AliasPolicy.
pub fn (t &Tensor[T]) copy_into(mut dst TensorMutView[T], policy memory.AliasPolicy) !u64 {
	v := t.as_view()!
	return v.copy_into(mut dst, policy)
}
