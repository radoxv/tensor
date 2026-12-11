module tensor

import base.errors
import memory

// Shape describes validated tensor dimensions up to max_rank inline on the stack (0 heap allocations).
// Explicit scalar fields (d0..d15) avoid V 0.5.3 transitive generic fixed-array memdup (vlang/v#33697).
// Zero value Shape{} is invalid (is_valid() == false) and fails closed.
pub struct Shape {
	ndim  int
	d0    i64
	d1    i64
	d2    i64
	d3    i64
	d4    i64
	d5    i64
	d6    i64
	d7    i64
	d8    i64
	d9    i64
	d10   i64
	d11   i64
	d12   i64
	d13   i64
	d14   i64
	d15   i64
	count u64
	valid bool
}

fn (s Shape) raw_dim(axis int) i64 {
	return match axis {
		0 { s.d0 }
		1 { s.d1 }
		2 { s.d2 }
		3 { s.d3 }
		4 { s.d4 }
		5 { s.d5 }
		6 { s.d6 }
		7 { s.d7 }
		8 { s.d8 }
		9 { s.d9 }
		10 { s.d10 }
		11 { s.d11 }
		12 { s.d12 }
		13 { s.d13 }
		14 { s.d14 }
		15 { s.d15 }
		else { 0 }
	}
}

fn translate_memory_error(err IError) IError {
	code := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	return match code {
		memory.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		memory.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded')
		}
		memory.err_invalid_alignment {
			errors.new_literal(err_invalid_alignment, .invalid_input, 'invalid alignment')
		}
		memory.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'allocation failed')
		}
		memory.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid policy')
		}
		memory.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'overlap denied')
		}
		memory.err_out_of_bounds {
			errors.new_literal(err_out_of_bounds, .invalid_input, 'out of bounds')
		}
		memory.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized')
		}
		memory.err_length_mismatch {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'length mismatch')
		}
		memory.err_invalid_size {
			errors.new_literal(err_invalid_shape, .invalid_input, 'invalid size')
		}
		else {
			if cat == .limit_exceeded {
				errors.new_literal(err_limit_exceeded, .limit_exceeded, 'resource limit exceeded')
			} else {
				errors.new_literal(err_invalid_shape, cat, 'memory error')
			}
		}
	}
}

fn build_shape_from_buf(ndim int, dims [16]i64) !Shape {
	if ndim < 0 || ndim > max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'shape rank exceeds max_rank')
	}
	mut has_zero := false
	for i := 0; i < ndim; i++ {
		if dims[i] < 0 {
			return errors.new_literal(err_invalid_shape, .invalid_input, 'negative shape dimension')
		}
		if dims[i] == 0 {
			has_zero = true
		}
	}
	mut count := u64(1)
	if has_zero {
		count = 0
	} else {
		for i := 0; i < ndim; i++ {
			count = memory.checked_mul_u64(count, u64(dims[i])) or {
				return translate_memory_error(err)
			}
		}
		if count > u64(max_i64) {
			return errors.new_literal(err_overflow, .invalid_input, 'shape element count overflows i64')
		}
	}
	return Shape{
		ndim:  ndim
		d0:    dims[0]
		d1:    dims[1]
		d2:    dims[2]
		d3:    dims[3]
		d4:    dims[4]
		d5:    dims[5]
		d6:    dims[6]
		d7:    dims[7]
		d8:    dims[8]
		d9:    dims[9]
		d10:   dims[10]
		d11:   dims[11]
		d12:   dims[12]
		d13:   dims[13]
		d14:   dims[14]
		d15:   dims[15]
		count: count
		valid: true
	}
}

// scalar_shape returns a valid rank-0 scalar Shape (rank == 0, numel == 1).
pub fn scalar_shape() Shape {
	return Shape{
		ndim:  0
		count: 1
		valid: true
	}
}

// new_shape constructs a validated Shape from []int dimensions.
// Fails with err_invalid_shape on rank > max_rank or negative dim, err_overflow on i64 product overflow.
pub fn new_shape(dims []int) !Shape {
	if dims.len > max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'shape rank exceeds max_rank')
	}
	mut buf := [16]i64{}
	for i := 0; i < dims.len; i++ {
		if dims[i] < 0 {
			return errors.new_literal(err_invalid_shape, .invalid_input, 'negative shape dimension')
		}
		buf[i] = i64(dims[i])
	}
	return build_shape_from_buf(dims.len, buf)
}

// new_shape_i64 constructs a validated Shape from []i64 dimensions.
pub fn new_shape_i64(dims []i64) !Shape {
	if dims.len > max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'shape rank exceeds max_rank')
	}
	mut buf := [16]i64{}
	for i := 0; i < dims.len; i++ {
		if dims[i] < 0 {
			return errors.new_literal(err_invalid_shape, .invalid_input, 'negative shape dimension')
		}
		buf[i] = dims[i]
	}
	return build_shape_from_buf(dims.len, buf)
}

// shape_1d constructs a validated 1D Shape without slice allocation.
pub fn shape_1d(d0 i64) !Shape {
	mut buf := [16]i64{}
	buf[0] = d0
	return build_shape_from_buf(1, buf)
}

// shape_2d constructs a validated 2D Shape without slice allocation.
pub fn shape_2d(d0 i64, d1 i64) !Shape {
	mut buf := [16]i64{}
	buf[0] = d0
	buf[1] = d1
	return build_shape_from_buf(2, buf)
}

// shape_3d constructs a validated 3D Shape without slice allocation.
pub fn shape_3d(d0 i64, d1 i64, d2 i64) !Shape {
	mut buf := [16]i64{}
	buf[0] = d0
	buf[1] = d1
	buf[2] = d2
	return build_shape_from_buf(3, buf)
}

// shape_4d constructs a validated 4D Shape without slice allocation.
pub fn shape_4d(d0 i64, d1 i64, d2 i64, d3 i64) !Shape {
	mut buf := [16]i64{}
	buf[0] = d0
	buf[1] = d1
	buf[2] = d2
	buf[3] = d3
	return build_shape_from_buf(4, buf)
}

// is_valid reports whether s was validly constructed.
pub fn (s Shape) is_valid() bool {
	return s.valid
}

// rank returns the number of axes (0 if invalid or scalar).
pub fn (s Shape) rank() int {
	return if s.valid { s.ndim } else { 0 }
}

// numel returns the logical element count (0 if invalid or empty; 1 for rank-0 scalar).
pub fn (s Shape) numel() u64 {
	return if s.valid { s.count } else { 0 }
}

// is_scalar reports whether s is a valid rank-0 scalar shape.
pub fn (s Shape) is_scalar() bool {
	return s.valid && s.ndim == 0
}

// is_empty reports whether s is invalid or has zero elements (consistent with TensorLayout/Tensor/views).
pub fn (s Shape) is_empty() bool {
	return !s.valid || s.count == 0
}

// dim returns the length of axis (0 <= axis < rank), failing closed on invalid shape or axis.
pub fn (s Shape) dim(axis int) !i64 {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if axis < 0 || axis >= s.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'axis out of bounds')
	}
	return s.raw_dim(axis)
}

// copy_dims_into copies s's dimensions into dst (requiring dst.len >= s.rank()), returning s.rank().
pub fn (s Shape) copy_dims_into(mut dst []i64) !int {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if dst.len < s.ndim {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'destination slice shorter than shape rank')
	}
	for i := 0; i < s.ndim; i++ {
		dst[i] = s.raw_dim(i)
	}
	return s.ndim
}

// equals reports whether s and other are both valid and have identical rank and dimensions.
pub fn (s Shape) equals(other Shape) bool {
	if !s.valid || !other.valid || s.ndim != other.ndim {
		return false
	}
	for i := 0; i < s.ndim; i++ {
		if s.raw_dim(i) != other.raw_dim(i) {
			return false
		}
	}
	return true
}

// broadcast computes the NumPy right-aligned broadcast shape of s and other.
// Fails with err_incompatible_broadcast on mismatched axes or err_overflow on product overflow.
pub fn (s Shape) broadcast(other Shape) !Shape {
	if !s.valid || !other.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	out_rank := if s.ndim > other.ndim { s.ndim } else { other.ndim }
	mut dims := [16]i64{}
	for k := 0; k < out_rank; k++ {
		sa := if k < s.ndim { s.raw_dim(s.ndim - 1 - k) } else { i64(1) }
		sb := if k < other.ndim { other.raw_dim(other.ndim - 1 - k) } else { i64(1) }
		out_idx := out_rank - 1 - k
		if sa == sb {
			dims[out_idx] = sa
		} else if sa == 1 {
			dims[out_idx] = sb
		} else if sb == 1 {
			dims[out_idx] = sa
		} else {
			return errors.new_literal(err_incompatible_broadcast, .invalid_input, 'incompatible broadcast dimensions')
		}
	}
	return build_shape_from_buf(out_rank, dims)
}

// squeeze removes axis iff dim(axis) == 1.
pub fn (s Shape) squeeze(axis int) !Shape {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if axis < 0 || axis >= s.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'axis out of bounds')
	}
	if s.raw_dim(axis) != 1 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'cannot squeeze non-singleton axis')
	}
	mut dims := [16]i64{}
	mut out_i := 0
	for i := 0; i < s.ndim; i++ {
		if i == axis {
			continue
		}
		dims[out_i] = s.raw_dim(i)
		out_i++
	}
	return build_shape_from_buf(s.ndim - 1, dims)
}

// unsqueeze inserts a length-1 axis at position axis (0 <= axis <= rank).
pub fn (s Shape) unsqueeze(axis int) !Shape {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if axis < 0 || axis > s.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'unsqueeze axis out of bounds')
	}
	if s.ndim >= max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'unsqueeze exceeds max_rank')
	}
	mut dims := [16]i64{}
	mut src_i := 0
	for i := 0; i <= s.ndim; i++ {
		if i == axis {
			dims[i] = 1
		} else {
			dims[i] = s.raw_dim(src_i)
			src_i++
		}
	}
	return build_shape_from_buf(s.ndim + 1, dims)
}
