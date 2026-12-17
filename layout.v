module tensor

import base.errors
import memory

// TensorLayout describes a validated strided addressing scheme over a backing element buffer
// inline on the stack (0 heap allocations). Explicit scalar stride fields (s0..s15) avoid
// V 0.5.3 transitive generic fixed-array memdup (vlang/v#33697).
// Supports positive, zero (broadcast), and negative (flipped) i64 element strides with exact
// min/max bounds proof against [0, buf_len).
// Zero value TensorLayout{} is invalid (is_valid() == false) and fails closed.
pub struct TensorLayout {
	shp     Shape
	s0      i64
	s1      i64
	s2      i64
	s3      i64
	s4      i64
	s5      i64
	s6      i64
	s7      i64
	s8      i64
	s9      i64
	s10     i64
	s11     i64
	s12     i64
	s13     i64
	s14     i64
	s15     i64
	off     i64
	buf_len i64
	valid   bool
}

fn (l TensorLayout) raw_stride(axis int) i64 {
	return match axis {
		0 { l.s0 }
		1 { l.s1 }
		2 { l.s2 }
		3 { l.s3 }
		4 { l.s4 }
		5 { l.s5 }
		6 { l.s6 }
		7 { l.s7 }
		8 { l.s8 }
		9 { l.s9 }
		10 { l.s10 }
		11 { l.s11 }
		12 { l.s12 }
		13 { l.s13 }
		14 { l.s14 }
		15 { l.s15 }
		else { 0 }
	}
}

fn checked_add_i64(a i64, b i64) !i64 {
	if b > 0 && a > max_i64 - b {
		return errors.new_literal(err_overflow, .invalid_input, 'i64 addition overflow')
	}
	if b < 0 && a < min_i64 - b {
		return errors.new_literal(err_overflow, .invalid_input, 'i64 addition underflow')
	}
	return a + b
}

fn checked_neg_i64(a i64) !i64 {
	if a == min_i64 {
		return errors.new_literal(err_overflow, .invalid_input, 'i64 negation overflow')
	}
	return -a
}

fn checked_mul_i64(a i64, b i64) !i64 {
	if a == 0 || b == 0 {
		return 0
	}
	if a == -1 && b == min_i64 {
		return errors.new_literal(err_overflow, .invalid_input, 'i64 multiplication overflow')
	}
	if b == -1 && a == min_i64 {
		return errors.new_literal(err_overflow, .invalid_input, 'i64 multiplication overflow')
	}
	if a > 0 {
		if b > 0 {
			if a > max_i64 / b {
				return errors.new_literal(err_overflow, .invalid_input, 'i64 multiplication overflow')
			}
		} else {
			if b < min_i64 / a {
				return errors.new_literal(err_overflow, .invalid_input, 'i64 multiplication overflow')
			}
		}
	} else {
		if b > 0 {
			if a < min_i64 / b {
				return errors.new_literal(err_overflow, .invalid_input, 'i64 multiplication overflow')
			}
		} else {
			if a < max_i64 / b {
				return errors.new_literal(err_overflow, .invalid_input, 'i64 multiplication overflow')
			}
		}
	}
	return a * b
}

fn abs_i64_u64(v i64) u64 {
	if v >= 0 {
		return u64(v)
	}
	if v == min_i64 {
		return u64(1) << 63
	}
	return u64(-v)
}

fn compute_layout_minmax(shape Shape, strides [16]i64, offset i64) !(i64, i64) {
	if shape.is_empty() {
		return offset, offset
	}
	mut min_idx := offset
	mut max_idx := offset
	for i := 0; i < shape.ndim; i++ {
		d := shape.raw_dim(i)
		if d <= 1 {
			continue
		}
		s := strides[i]
		extent := checked_mul_i64(d - 1, s)!
		if s > 0 {
			max_idx = checked_add_i64(max_idx, extent)!
		} else if s < 0 {
			min_idx = checked_add_i64(min_idx, extent)!
		}
	}
	return min_idx, max_idx
}

fn from_shape_strides_buf(shape Shape, strides [16]i64, offset i64, buf_len i64) !TensorLayout {
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if buf_len < 0 || offset < 0 {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'negative offset or buffer length')
	}
	if shape.is_empty() {
		if offset > buf_len {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'empty layout offset exceeds buffer length')
		}
	} else {
		min_idx, max_idx := compute_layout_minmax(shape, strides, offset)!
		if min_idx < 0 || max_idx >= buf_len {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'layout extent out of buffer bounds')
		}
	}
	return TensorLayout{
		shp:     shape
		s0:      strides[0]
		s1:      strides[1]
		s2:      strides[2]
		s3:      strides[3]
		s4:      strides[4]
		s5:      strides[5]
		s6:      strides[6]
		s7:      strides[7]
		s8:      strides[8]
		s9:      strides[9]
		s10:     strides[10]
		s11:     strides[11]
		s12:     strides[12]
		s13:     strides[13]
		s14:     strides[14]
		s15:     strides[15]
		off:     offset
		buf_len: buf_len
		valid:   true
	}
}

// contiguous_layout builds a compact C-order or F-order TensorLayout for shape.
pub fn contiguous_layout(shape Shape, order MemoryOrder) !TensorLayout {
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if order == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset memory order')
	}
	ndim := shape.rank()
	mut strides := [16]i64{}
	if ndim > 0 {
		mut running := i64(1)
		if order == .row_major {
			for i := ndim - 1; i >= 0; i-- {
				d := shape.raw_dim(i)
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
				d := shape.raw_dim(i)
				strides[i] = running
				if i + 1 < ndim {
					if d == 0 {
						running = 1
					} else {
						running = checked_mul_i64(running, d)!
					}
				}
			}
		}
	}
	return from_shape_strides_buf(shape, strides, 0, i64(shape.numel()))
}

// from_shape_strides builds a validated TensorLayout with explicit signed element strides,
// base element offset, and backing buffer length buf_len.
// Verifies checked min_offset >= 0 and max_offset < buf_len for all reachable indices.
pub fn from_shape_strides(shape Shape, strides []i64, offset i64, buf_len i64) !TensorLayout {
	if !shape.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized shape')
	}
	if strides.len != shape.ndim {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'strides length does not match shape rank')
	}
	mut sbuf := [16]i64{}
	for i := 0; i < strides.len; i++ {
		sbuf[i] = strides[i]
	}
	return from_shape_strides_buf(shape, sbuf, offset, buf_len)
}

// is_valid reports whether l was validly constructed and bounds-checked.
pub fn (l TensorLayout) is_valid() bool {
	return l.valid && l.shp.is_valid()
}

// shape returns the Shape of l.
pub fn (l TensorLayout) shape() Shape {
	return if l.valid { l.shp } else { Shape{} }
}

// rank returns the tensor rank of l.
pub fn (l TensorLayout) rank() int {
	return if l.valid { l.shp.rank() } else { 0 }
}

// numel returns the logical element count of l.
pub fn (l TensorLayout) numel() u64 {
	return if l.valid { l.shp.numel() } else { 0 }
}

// is_empty reports whether l is valid and has zero elements (or is invalid).
pub fn (l TensorLayout) is_empty() bool {
	return !l.valid || l.shp.is_empty()
}

// offset returns the base element offset of logical index (0, ..., 0).
pub fn (l TensorLayout) offset() i64 {
	return if l.valid { l.off } else { 0 }
}

// buffer_len returns the backing buffer length in elements against which l was verified.
pub fn (l TensorLayout) buffer_len() i64 {
	return if l.valid { l.buf_len } else { 0 }
}

// stride returns the signed element stride of axis (0 <= axis < rank).
pub fn (l TensorLayout) stride(axis int) !i64 {
	if !l.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if axis < 0 || axis >= l.shp.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'axis out of bounds')
	}
	return l.raw_stride(axis)
}

fn (l TensorLayout) copy_strides_buf() [16]i64 {
	return [l.s0, l.s1, l.s2, l.s3, l.s4, l.s5, l.s6, l.s7, l.s8, l.s9, l.s10, l.s11, l.s12, l.s13,
		l.s14, l.s15]!
}

// min_offset returns the minimum backing element index reachable by l.
pub fn (l TensorLayout) min_offset() !i64 {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	min_idx, _ := compute_layout_minmax(l.shp, l.copy_strides_buf(), l.off)!
	return min_idx
}

// max_offset returns the maximum backing element index reachable by l.
pub fn (l TensorLayout) max_offset() !i64 {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	_, max_idx := compute_layout_minmax(l.shp, l.copy_strides_buf(), l.off)!
	return max_idx
}

// offset_of computes the checked backing element index for multi-index indices.
pub fn (l TensorLayout) offset_of(indices []int) !i64 {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if indices.len != l.shp.ndim {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'index rank mismatch')
	}
	for i := 0; i < l.shp.ndim; i++ {
		idx := i64(indices[i])
		dim := l.shp.raw_dim(i)
		if idx < 0 || idx >= dim {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
		}
	}
	mut acc := l.off
	for i := 0; i < l.shp.ndim; i++ {
		idx := i64(indices[i])
		if idx != 0 {
			delta := checked_mul_i64(idx, l.raw_stride(i))!
			acc = checked_add_i64(acc, delta)!
		}
	}
	return acc
}

// offset_of_1d computes the checked backing element index for a 1D layout without slice allocation.
pub fn (l TensorLayout) offset_of_1d(i0 i64) !i64 {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if l.shp.ndim != 1 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected rank-1 layout')
	}
	if i0 < 0 || i0 >= l.shp.d0 {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
	}
	if i0 == 0 {
		return l.off
	}
	delta := checked_mul_i64(i0, l.s0)!
	return checked_add_i64(l.off, delta)
}

// offset_of_2d computes the checked backing element index for a 2D layout without slice allocation.
pub fn (l TensorLayout) offset_of_2d(i0 i64, i1 i64) !i64 {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if l.shp.ndim != 2 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected rank-2 layout')
	}
	if i0 < 0 || i0 >= l.shp.d0 || i1 < 0 || i1 >= l.shp.d1 {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
	}
	mut acc := l.off
	if i0 != 0 {
		acc = checked_add_i64(acc, checked_mul_i64(i0, l.s0)!)!
	}
	if i1 != 0 {
		acc = checked_add_i64(acc, checked_mul_i64(i1, l.s1)!)!
	}
	return acc
}

// offset_of_3d computes the checked backing element index for a 3D layout without slice allocation.
pub fn (l TensorLayout) offset_of_3d(i0 i64, i1 i64, i2 i64) !i64 {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if l.shp.ndim != 3 {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'expected rank-3 layout')
	}
	if i0 < 0 || i0 >= l.shp.d0 || i1 < 0 || i1 >= l.shp.d1 || i2 < 0 || i2 >= l.shp.d2 {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
	}
	mut acc := l.off
	if i0 != 0 {
		acc = checked_add_i64(acc, checked_mul_i64(i0, l.s0)!)!
	}
	if i1 != 0 {
		acc = checked_add_i64(acc, checked_mul_i64(i1, l.s1)!)!
	}
	if i2 != 0 {
		acc = checked_add_i64(acc, checked_mul_i64(i2, l.s2)!)!
	}
	return acc
}

// is_c_contiguous reports whether l traverses backing elements compactly in row-major C order.
pub fn (l TensorLayout) is_c_contiguous() bool {
	if !l.is_valid() {
		return false
	}
	if l.shp.count <= 1 {
		return true
	}
	mut expected := i64(1)
	for i := l.shp.ndim - 1; i >= 0; i-- {
		d := l.shp.raw_dim(i)
		if d == 1 {
			continue
		}
		if l.raw_stride(i) != expected {
			return false
		}
		expected *= d
	}
	return true
}

// is_f_contiguous reports whether l traverses backing elements compactly in column-major F order.
pub fn (l TensorLayout) is_f_contiguous() bool {
	if !l.is_valid() {
		return false
	}
	if l.shp.count <= 1 {
		return true
	}
	mut expected := i64(1)
	for i := 0; i < l.shp.ndim; i++ {
		d := l.shp.raw_dim(i)
		if d == 1 {
			continue
		}
		if l.raw_stride(i) != expected {
			return false
		}
		expected *= d
	}
	return true
}

// is_contiguous reports whether l is either C-contiguous or F-contiguous.
pub fn (l TensorLayout) is_contiguous() bool {
	return l.is_c_contiguous() || l.is_f_contiguous()
}

// has_internal_overlap reports conservatively whether distinct logical indices may alias the same
// backing element (returns false for all provably injective hierarchical strided layouts).
pub fn (l TensorLayout) has_internal_overlap() bool {
	if !l.is_valid() {
		return true
	}
	if l.shp.count <= 1 {
		return false
	}
	mut dims := [16]i64{}
	mut abs_strides := [16]u64{}
	mut n_active := 0
	for i := 0; i < l.shp.ndim; i++ {
		d := l.shp.raw_dim(i)
		if d <= 1 {
			continue
		}
		s := l.raw_stride(i)
		if s == 0 {
			return true
		}
		dims[n_active] = d
		abs_strides[n_active] = abs_i64_u64(s)
		n_active++
	}
	for i := 1; i < n_active; i++ {
		key_s := abs_strides[i]
		key_d := dims[i]
		mut j := i - 1
		for j >= 0 && abs_strides[j] > key_s {
			abs_strides[j + 1] = abs_strides[j]
			dims[j + 1] = dims[j]
			j--
		}
		abs_strides[j + 1] = key_s
		dims[j + 1] = key_d
	}
	mut span := u64(1)
	for i := 0; i < n_active; i++ {
		if abs_strides[i] < span {
			return true
		}
		step_span := memory.checked_mul_u64(u64(dims[i] - 1), abs_strides[i]) or {
			errors.destroy_error(err)
			return true
		}
		span = memory.checked_add_u64(span, step_span) or {
			errors.destroy_error(err)
			return true
		}
	}
	return false
}

// equals reports whether l and other are both valid and have identical shape, strides, offset, and buf_len.
pub fn (l TensorLayout) equals(other TensorLayout) bool {
	if !l.is_valid() || !other.is_valid() {
		return false
	}
	if !l.shp.equals(other.shp) || l.off != other.off || l.buf_len != other.buf_len {
		return false
	}
	for i := 0; i < l.shp.ndim; i++ {
		if l.raw_stride(i) != other.raw_stride(i) {
			return false
		}
	}
	return true
}

// transpose permutes axes by the exact permutation axes without copying.
pub fn (l TensorLayout) transpose(axes []int) !TensorLayout {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if axes.len != l.shp.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'transpose permutation length mismatch')
	}
	mut seen := [16]bool{}
	mut new_dims := [16]i64{}
	mut new_strides := [16]i64{}
	for i := 0; i < axes.len; i++ {
		ax := axes[i]
		if ax < 0 || ax >= l.shp.ndim {
			return errors.new_literal(err_invalid_axis, .invalid_input, 'transpose axis out of bounds')
		}
		if seen[ax] {
			return errors.new_literal(err_invalid_axis, .invalid_input, 'duplicate axis in transpose permutation')
		}
		seen[ax] = true
		new_dims[i] = l.shp.raw_dim(ax)
		new_strides[i] = l.raw_stride(ax)
	}
	shp := build_shape_from_buf(l.shp.ndim, new_dims)!
	return from_shape_strides_buf(shp, new_strides, l.off, l.buf_len)
}

// transpose_2d swaps axes 0 and 1 of a rank-2 layout without slice allocation.
pub fn (l TensorLayout) transpose_2d() !TensorLayout {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if l.shp.ndim != 2 {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'transpose_2d requires rank 2')
	}
	mut new_dims := [16]i64{}
	mut new_strides := [16]i64{}
	new_dims[0] = l.shp.d1
	new_dims[1] = l.shp.d0
	new_strides[0] = l.s1
	new_strides[1] = l.s0
	shp := build_shape_from_buf(2, new_dims)!
	return from_shape_strides_buf(shp, new_strides, l.off, l.buf_len)
}

// swap_axes swaps two valid axes a and b without copying.
pub fn (l TensorLayout) swap_axes(a int, b int) !TensorLayout {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if a < 0 || a >= l.shp.ndim || b < 0 || b >= l.shp.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'swap_axes axis out of bounds')
	}
	if a == b {
		return l
	}
	mut new_dims := [16]i64{}
	mut new_strides := [16]i64{}
	for i := 0; i < l.shp.ndim; i++ {
		new_dims[i] = l.shp.raw_dim(i)
		new_strides[i] = l.raw_stride(i)
	}
	new_dims[a] = l.shp.raw_dim(b)
	new_dims[b] = l.shp.raw_dim(a)
	new_strides[a] = l.raw_stride(b)
	new_strides[b] = l.raw_stride(a)
	shp := build_shape_from_buf(l.shp.ndim, new_dims)!
	return from_shape_strides_buf(shp, new_strides, l.off, l.buf_len)
}

// slice_axis narrows axis to the half-open strided range [start, end) with step >= 1.
pub fn (l TensorLayout) slice_axis(axis int, start i64, end i64, step i64) !TensorLayout {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if axis < 0 || axis >= l.shp.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'slice axis out of bounds')
	}
	d := l.shp.raw_dim(axis)
	if step < 1 || start < 0 || end < start || end > d {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'invalid slice range or step')
	}
	mut new_dims := [16]i64{}
	mut new_strides := [16]i64{}
	for i := 0; i < l.shp.ndim; i++ {
		new_dims[i] = l.shp.raw_dim(i)
		new_strides[i] = l.raw_stride(i)
	}
	mut new_off := l.off
	if end == start {
		new_dims[axis] = 0
	} else {
		new_dims[axis] = 1 + (end - start - 1) / step
		if !l.shp.is_empty() && start != 0 {
			off_delta := checked_mul_i64(start, l.raw_stride(axis))!
			new_off = checked_add_i64(new_off, off_delta)!
		}
		if new_dims[axis] == 1 || l.shp.is_empty() {
			new_strides[axis] = checked_mul_i64(l.raw_stride(axis), step) or {
				errors.destroy_error(err)
				l.raw_stride(axis)
			}
		} else {
			new_strides[axis] = checked_mul_i64(l.raw_stride(axis), step)!
		}
	}
	shp := build_shape_from_buf(l.shp.ndim, new_dims)!
	return from_shape_strides_buf(shp, new_strides, new_off, l.buf_len)
}

// flip_axis reverses logical order along axis using a negative stride without copying.
pub fn (l TensorLayout) flip_axis(axis int) !TensorLayout {
	if !l.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout')
	}
	if axis < 0 || axis >= l.shp.ndim {
		return errors.new_literal(err_invalid_axis, .invalid_input, 'flip axis out of bounds')
	}
	d := l.shp.raw_dim(axis)
	if d <= 1 {
		return l
	}
	s := l.raw_stride(axis)
	neg_s := if l.shp.is_empty() {
		checked_neg_i64(s) or {
			errors.destroy_error(err)
			s
		}
	} else {
		checked_neg_i64(s)!
	}
	mut new_off := l.off
	if !l.shp.is_empty() {
		delta := checked_mul_i64(d - 1, s)!
		new_off = checked_add_i64(l.off, delta)!
	}
	mut new_strides := l.copy_strides_buf()
	new_strides[axis] = neg_s
	return from_shape_strides_buf(l.shp, new_strides, new_off, l.buf_len)
}

// broadcast_to broadcasts l to target shape using zero strides on expanded axes.
pub fn (l TensorLayout) broadcast_to(target Shape) !TensorLayout {
	if !l.is_valid() || !target.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout or target shape')
	}
	if l.shp.ndim > target.ndim {
		return errors.new_literal(err_incompatible_broadcast, .invalid_input, 'cannot broadcast to lower rank')
	}
	mut new_strides := [16]i64{}
	for k := 0; k < target.ndim; k++ {
		td := target.raw_dim(target.ndim - 1 - k)
		out_idx := target.ndim - 1 - k
		if k < l.shp.ndim {
			sd := l.shp.raw_dim(l.shp.ndim - 1 - k)
			ss := l.raw_stride(l.shp.ndim - 1 - k)
			if sd == td {
				new_strides[out_idx] = ss
			} else if sd == 1 {
				new_strides[out_idx] = 0
			} else {
				return errors.new_literal(err_incompatible_broadcast, .invalid_input, 'incompatible broadcast dimensions')
			}
		} else {
			new_strides[out_idx] = 0
		}
	}
	return from_shape_strides_buf(target, new_strides, l.off, l.buf_len)
}

// reshape_view attempts a zero-copy reshape via stride coalescing, failing with err_non_contiguous if impossible.
pub fn (l TensorLayout) reshape_view(target Shape) !TensorLayout {
	if !l.is_valid() || !target.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized layout or target shape')
	}
	if l.shp.count != target.count {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'reshape element count mismatch')
	}
	if target.count <= 1 {
		mut out_strides := [16]i64{}
		mut running := i64(1)
		for j := target.ndim - 1; j >= 0; j-- {
			out_strides[j] = running
			if j > 0 {
				d := target.raw_dim(j)
				if d == 0 {
					running = 1
				} else {
					running = checked_mul_i64(running, d)!
				}
			}
		}
		return from_shape_strides_buf(target, out_strides, l.off, l.buf_len)
	}
	mut chunk_dims := [16]i64{}
	mut chunk_strides := [16]i64{}
	mut n_chunks := 0
	for i := l.shp.ndim - 1; i >= 0; i-- {
		d := l.shp.raw_dim(i)
		if d == 1 {
			continue
		}
		s := l.raw_stride(i)
		if n_chunks > 0 {
			prev_d := chunk_dims[n_chunks - 1]
			prev_s := chunk_strides[n_chunks - 1]
			expected_s := checked_mul_i64(prev_d, prev_s) or {
				errors.destroy_error(err)
				chunk_dims[n_chunks] = d
				chunk_strides[n_chunks] = s
				n_chunks++
				continue
			}
			if s == expected_s {
				chunk_dims[n_chunks - 1] = checked_mul_i64(prev_d, d)!
			} else {
				chunk_dims[n_chunks] = d
				chunk_strides[n_chunks] = s
				n_chunks++
			}
		} else {
			chunk_dims[0] = d
			chunk_strides[0] = s
			n_chunks = 1
		}
	}
	mut out_strides := [16]i64{}
	mut chunk_idx := 0
	mut rem_dim := chunk_dims[0]
	mut cur_stride := chunk_strides[0]
	for j := target.ndim - 1; j >= 0; j-- {
		td := target.raw_dim(j)
		if td == 1 {
			out_strides[j] = if j == target.ndim - 1 {
				i64(1)
			} else {
				checked_mul_i64(out_strides[j + 1], target.raw_dim(j + 1)) or {
					errors.destroy_error(err)
					i64(1)
				}
			}
			continue
		}
		for rem_dim == 1 && chunk_idx + 1 < n_chunks {
			chunk_idx++
			rem_dim = chunk_dims[chunk_idx]
			cur_stride = chunk_strides[chunk_idx]
		}
		if rem_dim % td != 0 {
			return errors.new_literal(err_non_contiguous, .invalid_input, 'cannot reshape non-contiguous layout without copying')
		}
		out_strides[j] = cur_stride
		rem_dim /= td
		if rem_dim > 1 {
			cur_stride = checked_mul_i64(cur_stride, td)!
		}
	}
	return from_shape_strides_buf(target, out_strides, l.off, l.buf_len)
}
