module tensor

import base.errors
import memory

fn alloc_uncollectable_zeroed(size uint) voidptr {
	$if gcboehm ? {
		ptr := unsafe { voidptr(C.GC_MALLOC_UNCOLLECTABLE(size)) }
		if ptr != unsafe { nil } {
			unsafe { vmemset(ptr, 0, int(size)) }
		}
		return ptr
	} $else {
		return unsafe { vcalloc(int(size)) }
	}
}

fn free_uncollectable(ptr voidptr) {
	if ptr == unsafe { nil } {
		return
	}
	$if gcboehm ? {
		unsafe { C.GC_FREE(ptr) }
	} $else {
		unsafe { free(ptr) }
	}
}

struct DLPackBorrowedCtx {
	shape_ptr   &i64 = unsafe { nil }
	strides_ptr &i64 = unsafe { nil }
}

struct DLPackOwnedCtx[T] {
mut:
	buf         memory.Buffer[T]
	has_buf     bool
	shape_ptr   &i64 = unsafe { nil }
	strides_ptr &i64 = unsafe { nil }
}

fn dlpack_borrowed_deleter(managed &DLManagedTensorVersioned) {
	if managed == unsafe { nil } {
		return
	}
	ctx := unsafe { &DLPackBorrowedCtx(managed.manager_ctx) }
	if ctx != unsafe { nil } {
		if ctx.shape_ptr != unsafe { nil } {
			free_uncollectable(voidptr(ctx.shape_ptr))
		}
		if ctx.strides_ptr != unsafe { nil } {
			free_uncollectable(voidptr(ctx.strides_ptr))
		}
		free_uncollectable(voidptr(ctx))
	}
	free_uncollectable(voidptr(managed))
}

fn dlpack_owned_deleter[T](managed &DLManagedTensorVersioned) {
	if managed == unsafe { nil } {
		return
	}
	mut ctx := unsafe { &DLPackOwnedCtx[T](managed.manager_ctx) }
	if ctx != unsafe { nil } {
		if ctx.has_buf {
			ctx.buf.destroy()
		}
		if ctx.shape_ptr != unsafe { nil } {
			free_uncollectable(voidptr(ctx.shape_ptr))
		}
		if ctx.strides_ptr != unsafe { nil } {
			free_uncollectable(voidptr(ctx.strides_ptr))
		}
		free_uncollectable(voidptr(ctx))
	}
	free_uncollectable(voidptr(managed))
}

// DLPack v1.0 C-ABI constants (aligned with dmlc/dlpack v1.0; 64-bit little-endian ABI verified).
pub const dlpack_major_version = u32(1)
pub const dlpack_minor_version = u32(0)

pub const dlpack_flag_bitmask_read_only = u64(1) << 0
pub const dlpack_flag_bitmask_is_copied = u64(1) << 1
pub const dlpack_flag_bitmask_is_subbyte_type_padded = u64(1) << 2

pub const dl_dtype_int = u8(0)
pub const dl_dtype_uint = u8(1)
pub const dl_dtype_float = u8(2)
pub const dl_dtype_opaque_handle = u8(3)
pub const dl_dtype_bfloat = u8(4)
pub const dl_dtype_complex = u8(5)
pub const dl_dtype_bool = u8(6)

pub const dl_device_cpu = i32(1)
pub const dl_device_cuda = i32(2)
pub const dl_device_cuda_host = i32(3)
pub const dl_device_opencl = i32(4)
pub const dl_device_vulkan = i32(7)
pub const dl_device_metal = i32(8)
pub const dl_device_rocm = i32(10)
pub const dl_device_webgpu = i32(15)

// DLPackVersion mirrors DLPack v1.0 DLPackVersion (8 bytes, align 4).
pub struct DLPackVersion {
pub:
	major u32
	minor u32
}

// DLDevice mirrors DLPack v1.0 DLDevice (8 bytes, align 4).
pub struct DLDevice {
pub:
	device_type i32
	device_id   i32
}

// DLDataType mirrors DLPack v1.0 DLDataType (4 bytes, align 2).
pub struct DLDataType {
pub:
	code  u8
	bits  u8
	lanes u16
}

// DLTensor mirrors DLPack v1.0 DLTensor (48 bytes on 64-bit; offsets 0, 8, 16, 20, 24, 32, 40).
pub struct DLTensor {
pub mut:
	data        voidptr
	device      DLDevice
	ndim        i32
	dtype       DLDataType
	shape       &i64 = unsafe { nil }
	strides     &i64 = unsafe { nil }
	byte_offset u64
}

// DLPackVersionedDeleter mirrors C `void (*deleter)(struct DLManagedTensorVersioned *self)`.
pub type DLPackVersionedDeleter = fn (&DLManagedTensorVersioned)

// DLManagedTensorVersioned mirrors DLPack v1.0 DLManagedTensorVersioned (80 bytes on 64-bit;
// offsets: version=0, manager_ctx=8, deleter=16, flags=24, dl_tensor=32).
pub struct DLManagedTensorVersioned {
pub mut:
	version     DLPackVersion
	manager_ctx voidptr
	deleter     DLPackVersionedDeleter = unsafe { nil }
	flags       u64
	dl_tensor   DLTensor
}

// DLPackCapsule is a single-owner handle managing an exported or adopted DLManagedTensorVersioned.
// Zero value DLPackCapsule{} is invalid (is_valid() == false) and fails closed.
// Under default Boehm GC, exported contexts are GC-rooted until their deleter runs so
// take_managed_ptr() never allows premature collection of moved memory.Buffer[T] storage.
// Release via idempotent destroy(), or transfer once via take_managed_ptr() / consume_dlpack_copy().
pub struct DLPackCapsule {
mut:
	managed       &DLManagedTensorVersioned = unsafe { nil }
	storage_elems i64
	owns_storage  bool
	consumed      bool
	valid         bool
}

// to_dlpack converts a valid DType to its DLPack DLDataType descriptor.
pub fn (d DType) to_dlpack() !DLDataType {
	return match d {
		.unset { errors.new_literal(err_invalid_policy, .invalid_input, 'unset dtype') }
		.f64 {
			DLDataType{
				code:  dl_dtype_float
				bits:  64
				lanes: 1
			}
		}
		.f32 {
			DLDataType{
				code:  dl_dtype_float
				bits:  32
				lanes: 1
			}
		}
		.i64 {
			DLDataType{
				code:  dl_dtype_int
				bits:  64
				lanes: 1
			}
		}
		.i32 {
			DLDataType{
				code:  dl_dtype_int
				bits:  32
				lanes: 1
			}
		}
		.i16 {
			DLDataType{
				code:  dl_dtype_int
				bits:  16
				lanes: 1
			}
		}
		.i8 {
			DLDataType{
				code:  dl_dtype_int
				bits:  8
				lanes: 1
			}
		}
		.u64 {
			DLDataType{
				code:  dl_dtype_uint
				bits:  64
				lanes: 1
			}
		}
		.u32 {
			DLDataType{
				code:  dl_dtype_uint
				bits:  32
				lanes: 1
			}
		}
		.u16 {
			DLDataType{
				code:  dl_dtype_uint
				bits:  16
				lanes: 1
			}
		}
		.u8 {
			DLDataType{
				code:  dl_dtype_uint
				bits:  8
				lanes: 1
			}
		}
		.boolean {
			DLDataType{
				code:  dl_dtype_bool
				bits:  8
				lanes: 1
			}
		}
	}
}

// dtype_from_dlpack converts a DLPack DLDataType (requiring lanes == 1) to DType.
pub fn dtype_from_dlpack(dt DLDataType) !DType {
	if dt.lanes != 1 {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'unsupported DLPack dtype lanes')
	}
	match dt.code {
		dl_dtype_float {
			if dt.bits == 64 {
				return .f64
			}
			if dt.bits == 32 {
				return .f32
			}
		}
		dl_dtype_int {
			if dt.bits == 64 {
				return .i64
			}
			if dt.bits == 32 {
				return .i32
			}
			if dt.bits == 16 {
				return .i16
			}
			if dt.bits == 8 {
				return .i8
			}
		}
		dl_dtype_uint {
			if dt.bits == 64 {
				return .u64
			}
			if dt.bits == 32 {
				return .u32
			}
			if dt.bits == 16 {
				return .u16
			}
			if dt.bits == 8 {
				return .u8
			}
		}
		dl_dtype_bool {
			if dt.bits == 8 {
				return .boolean
			}
		}
		else {}
	}
	return errors.new_literal(err_dtype_mismatch, .invalid_input, 'unsupported DLPack dtype')
}

// to_dlpack converts a valid Device to its DLPack DLDevice descriptor.
pub fn (d Device) to_dlpack() !DLDevice {
	if d.kind == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset device type')
	}
	if !d.is_valid() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'invalid device')
	}
	dtype_code := match d.kind {
		.unset { i32(0) }
		.cpu { dl_device_cpu }
		.cuda { dl_device_cuda }
		.cuda_host { dl_device_cuda_host }
		.opencl { dl_device_opencl }
		.vulkan { dl_device_vulkan }
		.metal { dl_device_metal }
		.rocm { dl_device_rocm }
		.webgpu { dl_device_webgpu }
	}
	return DLDevice{
		device_type: dtype_code
		device_id:   d.id
	}
}

// device_from_dlpack converts a DLPack DLDevice to a validated Device.
pub fn device_from_dlpack(dev DLDevice) !Device {
	kind := match dev.device_type {
		dl_device_cpu { DeviceType.cpu }
		dl_device_cuda { DeviceType.cuda }
		dl_device_cuda_host { DeviceType.cuda_host }
		dl_device_opencl { DeviceType.opencl }
		dl_device_vulkan { DeviceType.vulkan }
		dl_device_metal { DeviceType.metal }
		dl_device_rocm { DeviceType.rocm }
		dl_device_webgpu { DeviceType.webgpu }
		else {
			return errors.new_literal(err_unsupported_device, .unsupported, 'unsupported DLPack device type')
		}
	}
	return new_device(kind, dev.device_id)
}

// export_dlpack_borrowed creates a DLPackCapsule borrowing view's live backing memory.
// Sets flags = dlpack_flag_bitmask_read_only. Deleter frees only DLPack metadata, never the borrowed buffer.
pub fn export_dlpack_borrowed[T](view TensorView[T]) !DLPackCapsule {
	dt := dtype_of[T]()!
	if !view.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized view')
	}
	dldt := dt.to_dlpack()!
	dldev := view.dev.to_dlpack()!
	mut data_ptr := unsafe { nil }
	mut byte_off := u64(0)
	if !view.is_empty() {
		data_ptr = voidptr(view.ptr)
		byte_off = memory.checked_mul_u64(u64(view.layout.off), u64(sizeof(T))) or {
			return translate_memory_error(err)
		}
		if data_ptr != unsafe { nil } {
			_ = checked_eff_addr[T](view.ptr, view.layout.off)!
			min_off := view.layout.min_offset()!
			max_off := view.layout.max_offset()!
			_, _ := checked_byte_span[T](view.ptr, min_off, max_off)!
		}
	}
	ndim := view.layout.rank()
	mut shape_ptr := unsafe { &i64(nil) }
	mut strides_ptr := unsafe { &i64(nil) }
	mut ctx := unsafe { &DLPackBorrowedCtx(nil) }
	mut managed := unsafe { &DLManagedTensorVersioned(nil) }
	mut ok := false
	defer {
		if !ok {
			if shape_ptr != unsafe { nil } {
				free_uncollectable(voidptr(shape_ptr))
			}
			if strides_ptr != unsafe { nil } {
				free_uncollectable(voidptr(strides_ptr))
			}
			if ctx != unsafe { nil } {
				free_uncollectable(voidptr(ctx))
			}
			if managed != unsafe { nil } {
				free_uncollectable(voidptr(managed))
			}
		}
	}
	if ndim > 0 {
		arr_bytes := memory.checked_mul_u64(u64(ndim), u64(sizeof(i64))) or {
			return translate_memory_error(err)
		}
		if arr_bytes > u64(max_int) {
			return errors.new_literal(err_overflow, .invalid_input, 'DLPack metadata size overflow')
		}
		shape_raw := alloc_uncollectable_zeroed(uint(arr_bytes))
		if shape_raw == unsafe { nil } {
			return errors.new_literal(err_allocation_failed, .unavailable, 'DLPack shape allocation failed')
		}
		shape_ptr = unsafe { &i64(shape_raw) }
		strides_raw := alloc_uncollectable_zeroed(uint(arr_bytes))
		if strides_raw == unsafe { nil } {
			return errors.new_literal(err_allocation_failed, .unavailable, 'DLPack strides allocation failed')
		}
		strides_ptr = unsafe { &i64(strides_raw) }
		for i := 0; i < ndim; i++ {
			unsafe {
				shape_ptr[i] = view.layout.shp.raw_dim(i)
				strides_ptr[i] = view.layout.raw_stride(i)
			}
		}
	}
	ctx_raw := alloc_uncollectable_zeroed(sizeof(DLPackBorrowedCtx))
	if ctx_raw == unsafe { nil } {
		return errors.new_literal(err_allocation_failed, .unavailable, 'DLPack context allocation failed')
	}
	ctx = unsafe { &DLPackBorrowedCtx(ctx_raw) }
	unsafe {
		*ctx = DLPackBorrowedCtx{
			shape_ptr:   shape_ptr
			strides_ptr: strides_ptr
		}
	}
	managed_raw := alloc_uncollectable_zeroed(sizeof(DLManagedTensorVersioned))
	if managed_raw == unsafe { nil } {
		return errors.new_literal(err_allocation_failed, .unavailable, 'DLManagedTensorVersioned allocation failed')
	}
	managed = unsafe { &DLManagedTensorVersioned(managed_raw) }
	unsafe {
		*managed = DLManagedTensorVersioned{
			version:     DLPackVersion{
				major: dlpack_major_version
				minor: dlpack_minor_version
			}
			manager_ctx: voidptr(ctx)
			deleter:     dlpack_borrowed_deleter
			flags:       dlpack_flag_bitmask_read_only
			dl_tensor:   DLTensor{
				data:        data_ptr
				device:      dldev
				ndim:        i32(ndim)
				dtype:       dldt
				shape:       shape_ptr
				strides:     strides_ptr
				byte_offset: byte_off
			}
		}
	}
	ok = true
	return DLPackCapsule{
		managed:       managed
		storage_elems: view.layout.buf_len
		owns_storage:  false
		consumed:      false
		valid:         true
	}
}

// into_dlpack moves ownership of t's memory.Buffer[T] (and any budget lease) into a DLPackCapsule
// in O(1) without copying, zeroing t only after all fallible metadata allocations succeed.
// Deleter destroys the moved Buffer[T] (closing any budget lease) and frees DLPack metadata.
pub fn into_dlpack[T](mut t Tensor[T]) !DLPackCapsule {
	dt := dtype_of[T]()!
	if !t.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor')
	}
	dldt := dt.to_dlpack()!
	dldev := t.dev.to_dlpack()!
	mut data_ptr := unsafe { nil }
	if t.has_buf {
		addr := t.buf.address() or { return translate_memory_error(err) }
		data_ptr = voidptr(addr)
	}
	ndim := t.layout.rank()
	mut shape_ptr := unsafe { &i64(nil) }
	mut strides_ptr := unsafe { &i64(nil) }
	mut ctx := unsafe { &DLPackOwnedCtx[T](nil) }
	mut managed := unsafe { &DLManagedTensorVersioned(nil) }
	mut ok := false
	defer {
		if !ok {
			if shape_ptr != unsafe { nil } {
				free_uncollectable(voidptr(shape_ptr))
			}
			if strides_ptr != unsafe { nil } {
				free_uncollectable(voidptr(strides_ptr))
			}
			if ctx != unsafe { nil } {
				free_uncollectable(voidptr(ctx))
			}
			if managed != unsafe { nil } {
				free_uncollectable(voidptr(managed))
			}
		}
	}
	if ndim > 0 {
		arr_bytes := memory.checked_mul_u64(u64(ndim), u64(sizeof(i64))) or {
			return translate_memory_error(err)
		}
		if arr_bytes > u64(max_int) {
			return errors.new_literal(err_overflow, .invalid_input, 'DLPack metadata size overflow')
		}
		shape_raw := alloc_uncollectable_zeroed(uint(arr_bytes))
		if shape_raw == unsafe { nil } {
			return errors.new_literal(err_allocation_failed, .unavailable, 'DLPack shape allocation failed')
		}
		shape_ptr = unsafe { &i64(shape_raw) }
		strides_raw := alloc_uncollectable_zeroed(uint(arr_bytes))
		if strides_raw == unsafe { nil } {
			return errors.new_literal(err_allocation_failed, .unavailable, 'DLPack strides allocation failed')
		}
		strides_ptr = unsafe { &i64(strides_raw) }
		for i := 0; i < ndim; i++ {
			unsafe {
				shape_ptr[i] = t.layout.shp.raw_dim(i)
				strides_ptr[i] = t.layout.raw_stride(i)
			}
		}
	}
	ctx_raw := alloc_uncollectable_zeroed(sizeof(DLPackOwnedCtx[T]))
	if ctx_raw == unsafe { nil } {
		return errors.new_literal(err_allocation_failed, .unavailable, 'DLPack owned context allocation failed')
	}
	ctx = unsafe { &DLPackOwnedCtx[T](ctx_raw) }
	managed_raw := alloc_uncollectable_zeroed(sizeof(DLManagedTensorVersioned))
	if managed_raw == unsafe { nil } {
		return errors.new_literal(err_allocation_failed, .unavailable, 'DLManagedTensorVersioned allocation failed')
	}
	managed = unsafe { &DLManagedTensorVersioned(managed_raw) }
	storage_elems := t.layout.buf_len
	unsafe {
		*ctx = DLPackOwnedCtx[T]{
			buf:         t.buf
			has_buf:     t.has_buf
			shape_ptr:   shape_ptr
			strides_ptr: strides_ptr
		}
		*managed = DLManagedTensorVersioned{
			version:     DLPackVersion{
				major: dlpack_major_version
				minor: dlpack_minor_version
			}
			manager_ctx: voidptr(ctx)
			deleter:     dlpack_owned_deleter[T]
			flags:       0
			dl_tensor:   DLTensor{
				data:        data_ptr
				device:      dldev
				ndim:        i32(ndim)
				dtype:       dldt
				shape:       shape_ptr
				strides:     strides_ptr
				byte_offset: 0
			}
		}
	}
	t = Tensor[T]{}
	ok = true
	return DLPackCapsule{
		managed:       managed
		storage_elems: storage_elems
		owns_storage:  true
		consumed:      false
		valid:         true
	}
}

// is_valid reports whether c holds a live, unconsumed DLManagedTensorVersioned.
pub fn (c &DLPackCapsule) is_valid() bool {
	return c.valid && !c.consumed && c.managed != unsafe { nil }
}

// is_consumed reports whether c was already transferred to an external consumer.
pub fn (c &DLPackCapsule) is_consumed() bool {
	return c.consumed
}

// owns_data reports whether c's deleter owns and releases the underlying tensor buffer.
pub fn (c &DLPackCapsule) owns_data() bool {
	return c.valid && c.owns_storage
}

// flags returns the DLPack v1.0 flags bitmask (0 if invalid or consumed).
pub fn (c &DLPackCapsule) flags() u64 {
	if !c.is_valid() {
		return 0
	}
	return c.managed.flags
}

// dtype returns the DType described by c, failing closed with err_already_consumed or err_uninitialized.
pub fn (c &DLPackCapsule) dtype() !DType {
	if c.consumed {
		return errors.new_literal(err_already_consumed, .closed, 'DLPackCapsule already consumed')
	}
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized DLPackCapsule')
	}
	return dtype_from_dlpack(c.managed.dl_tensor.dtype)
}

// device returns the Device described by c, failing closed if invalid or consumed.
pub fn (c &DLPackCapsule) device() !Device {
	if c.consumed {
		return errors.new_literal(err_already_consumed, .closed, 'DLPackCapsule already consumed')
	}
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized DLPackCapsule')
	}
	return device_from_dlpack(c.managed.dl_tensor.device)
}

// shape returns the validated Shape described by c, failing closed if invalid or consumed.
pub fn (c &DLPackCapsule) shape() !Shape {
	if c.consumed {
		return errors.new_literal(err_already_consumed, .closed, 'DLPackCapsule already consumed')
	}
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized DLPackCapsule')
	}
	ndim := int(c.managed.dl_tensor.ndim)
	if ndim < 0 || ndim > max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'invalid DLPack ndim')
	}
	if ndim > 0 && c.managed.dl_tensor.shape == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil DLPack shape pointer')
	}
	mut dims := [16]i64{}
	for i := 0; i < ndim; i++ {
		dims[i] = unsafe { c.managed.dl_tensor.shape[i] }
	}
	return build_shape_from_buf(ndim, dims)
}

// as_view returns a validated read-only TensorView[T] borrowing c's live data while c stays alive.
pub fn (c &DLPackCapsule) as_view[T]() !TensorView[T] {
	_ = dtype_of[T]()!
	if c.consumed {
		return errors.new_literal(err_already_consumed, .closed, 'DLPackCapsule already consumed')
	}
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized DLPackCapsule')
	}
	v := unsafe { unsafe_view_from_dlpack[T](c.managed, c.storage_elems)! }
	return v
}

// take_managed_ptr transfers ownership of the underlying C &DLManagedTensorVersioned once.
// Fails with err_already_consumed on repeated calls; caller becomes responsible for calling deleter.
pub fn (mut c DLPackCapsule) take_managed_ptr() !&DLManagedTensorVersioned {
	if c.consumed {
		return errors.new_literal(err_already_consumed, .closed, 'DLPackCapsule already consumed')
	}
	if !c.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized DLPackCapsule')
	}
	ptr := c.managed
	c.consumed = true
	c.valid = false
	c.managed = unsafe { nil }
	return ptr
}

// destroy releases an unconsumed DLPackCapsule idempotently via its deleter under -gc none.
// Safe no-op if c is uninitialized or already consumed; preserves is_consumed() == true when consumed.
pub fn (mut c DLPackCapsule) destroy() {
	if c.consumed {
		c.managed = unsafe { nil }
		c.valid = false
		return
	}
	if c.valid && c.managed != unsafe { nil } {
		managed := c.managed
		c.managed = unsafe { nil }
		c.valid = false
		if voidptr(managed.deleter) != unsafe { nil } {
			managed.deleter(managed)
		}
	}
	c = DLPackCapsule{}
}

// unsafe_view_from_dlpack validates a foreign C &DLManagedTensorVersioned against storage_elems
// (total elements of type T measured from dl_tensor.data byte 0) and returns a borrowed TensorView[T].
// Supports strides == nil as compact C-order per DLPack v1.0. Rejects unsupported major version,
// non-CPU device, dtype mismatch, unaligned byte_offset or effective address, and out-of-bounds extents.
// Safety: caller guarantees managed, its shape/strides arrays, and [data, data + storage_elems*sizeof(T))
// remain valid and immutable for the lifetime of the returned view.
@[unsafe]
pub fn unsafe_view_from_dlpack[T](managed &DLManagedTensorVersioned, storage_elems i64) !TensorView[T] {
	expected_dt := dtype_of[T]()!
	if managed == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil DLManagedTensorVersioned')
	}
	if managed.version.major != dlpack_major_version {
		return errors.new_literal(err_unsupported_version, .unsupported, 'unsupported DLPack major version')
	}
	dev := device_from_dlpack(managed.dl_tensor.device)!
	if !dev.is_cpu() {
		return errors.new_literal(err_unsupported_device, .unsupported, 'non-CPU DLPack device unsupported')
	}
	dt := dtype_from_dlpack(managed.dl_tensor.dtype)!
	if dt != expected_dt {
		return errors.new_literal(err_dtype_mismatch, .invalid_input, 'DLPack dtype mismatch')
	}
	ndim := int(managed.dl_tensor.ndim)
	if ndim < 0 || ndim > max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'invalid DLPack ndim')
	}
	if storage_elems < 0 {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'negative DLPack storage_elems')
	}
	elem_sz := u64(sizeof(T))
	if managed.dl_tensor.byte_offset % elem_sz != 0 {
		return errors.new_literal(err_invalid_alignment, .invalid_input, 'DLPack byte_offset not aligned to element size')
	}
	off_u64 := managed.dl_tensor.byte_offset / elem_sz
	if off_u64 > u64(max_i64) {
		return errors.new_literal(err_overflow, .invalid_input, 'DLPack element offset overflows i64')
	}
	offset := i64(off_u64)
	if ndim > 0 && managed.dl_tensor.shape == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil DLPack shape pointer')
	}
	mut dims := [16]i64{}
	for i := 0; i < ndim; i++ {
		dims[i] = unsafe { managed.dl_tensor.shape[i] }
	}
	shp := build_shape_from_buf(ndim, dims)!
	mut strides := [16]i64{}
	if managed.dl_tensor.strides == unsafe { nil } {
		mut running := i64(1)
		for i := ndim - 1; i >= 0; i-- {
			d := shp.raw_dim(i)
			strides[i] = running
			if i > 0 {
				if d == 0 {
					running = 1
				} else {
					running = checked_mul_i64(running, d)!
				}
			}
		}
	} else {
		for i := 0; i < ndim; i++ {
			strides[i] = unsafe { managed.dl_tensor.strides[i] }
		}
	}
	layout := from_shape_strides_buf(shp, strides, offset, storage_elems)!
	if managed.dl_tensor.data == unsafe { nil } {
		if !shp.is_empty() || managed.dl_tensor.byte_offset != 0 {
			return errors.new_literal(err_uninitialized, .invalid_input, 'nil DLPack data pointer')
		}
		return TensorView[T]{
			ptr:    unsafe { nil }
			layout: layout
			dev:    dev
			dt:     dt
			align:  memory.align_of[T]()
			valid:  true
		}
	}
	storage_bytes := memory.checked_mul_u64(u64(storage_elems), elem_sz) or {
		return translate_memory_error(err)
	}
	eff_addr := memory.checked_add_u64(u64(managed.dl_tensor.data), managed.dl_tensor.byte_offset) or {
		return translate_memory_error(err)
	}
	_ = memory.checked_add_u64(u64(managed.dl_tensor.data), storage_bytes) or {
		return translate_memory_error(err)
	}
	nat := memory.align_of[T]()
	if eff_addr % nat != 0 {
		return errors.new_literal(err_invalid_alignment, .invalid_input, 'DLPack effective address is unaligned')
	}
	return TensorView[T]{
		ptr:    unsafe { &T(managed.dl_tensor.data) }
		layout: layout
		dev:    dev
		dt:     dt
		align:  nat
		valid:  true
	}
}

// unsafe_adopt_dlpack adopts ownership of a foreign &DLManagedTensorVersioned into a DLPackCapsule
// whose destroy() will invoke managed.deleter(managed) once.
// Safety: caller transfers exclusive ownership of managed and guarantees storage_elems accurately
// reflects the backing element capacity measured from dl_tensor.data byte 0.
@[unsafe]
pub fn unsafe_adopt_dlpack(managed &DLManagedTensorVersioned, storage_elems i64) !DLPackCapsule {
	if managed == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil DLManagedTensorVersioned')
	}
	if managed.version.major != dlpack_major_version {
		return errors.new_literal(err_unsupported_version, .unsupported, 'unsupported DLPack major version')
	}
	_ = device_from_dlpack(managed.dl_tensor.device)!
	_ = dtype_from_dlpack(managed.dl_tensor.dtype)!
	ndim := int(managed.dl_tensor.ndim)
	if ndim < 0 || ndim > max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'invalid DLPack ndim')
	}
	if storage_elems < 0 {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'negative DLPack storage_elems')
	}
	if ndim > 0 && managed.dl_tensor.shape == unsafe { nil } {
		return errors.new_literal(err_uninitialized, .invalid_input, 'nil DLPack shape pointer')
	}
	mut dims := [16]i64{}
	for i := 0; i < ndim; i++ {
		dims[i] = unsafe { managed.dl_tensor.shape[i] }
	}
	_ = build_shape_from_buf(ndim, dims)!
	return DLPackCapsule{
		managed:       unsafe { managed }
		storage_elems: storage_elems
		owns_storage:  true
		consumed:      false
		valid:         true
	}
}

// from_dlpack_copy validates cap and materializes an independent owned Tensor[T] in order without consuming cap.
pub fn from_dlpack_copy[T](cap &DLPackCapsule, order MemoryOrder) !Tensor[T] {
	_ = dtype_of[T]()!
	if cap.consumed {
		return errors.new_literal(err_already_consumed, .closed, 'DLPackCapsule already consumed')
	}
	if !cap.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized DLPackCapsule')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	v := unsafe { unsafe_view_from_dlpack[T](cap.managed, cap.storage_elems)! }
	return v.clone(order)
}

// consume_dlpack_copy validates cap, copies elements into a new owned Tensor[T] in order, and
// releases cap atomically. On validation or allocation error, cap remains valid and unconsumed.
pub fn consume_dlpack_copy[T](mut cap DLPackCapsule, order MemoryOrder) !Tensor[T] {
	t := from_dlpack_copy[T](cap, order)!
	cap.destroy()
	return t
}
