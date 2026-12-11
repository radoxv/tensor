module quantized

import base.errors
import kernels
import kernels.numeric
import math
import memory
import tensor

// Local stable error codes for module tensor.quantized (66100..66199).
pub const err_invalid_policy = 66101
pub const err_invalid_scale = 66102
pub const err_invalid_zero_point = 66103
pub const err_invalid_shape = 66104
pub const err_shape_mismatch = 66105
pub const err_nan_or_inf = 66106
pub const err_overflow = 66107
pub const err_uninitialized = 66108
pub const err_corrupt_format = 66109
pub const err_unsupported_format = 66110
pub const err_invalid_calibration = 66111
pub const err_out_of_bounds = 66112
pub const err_allocation_failed = 66113
pub const err_limit_exceeded = 66114
pub const err_overlap_denied = 66115

fn translate_lower_error(err IError) IError {
	code := errors.code_of(err)
	cat := errors.category_of(err)
	errors.destroy_error(err)
	return match code {
		tensor.err_invalid_policy, memory.err_invalid_policy, kernels.err_invalid_policy,
		numeric.err_invalid_policy {
			errors.new_literal(err_invalid_policy, .invalid_input, 'invalid policy')
		}
		tensor.err_invalid_shape, tensor.err_invalid_axis, memory.err_invalid_size {
			errors.new_literal(err_invalid_shape, .invalid_input, 'invalid shape')
		}
		tensor.err_shape_mismatch, memory.err_length_mismatch, kernels.err_length_mismatch,
		numeric.err_length_mismatch {
			errors.new_literal(err_shape_mismatch, .invalid_input, 'shape mismatch')
		}
		tensor.err_nan_or_inf, kernels.err_nan_or_inf, numeric.err_nan_or_inf {
			errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite value')
		}
		tensor.err_overflow, memory.err_overflow, kernels.err_overflow, numeric.err_overflow {
			errors.new_literal(err_overflow, .invalid_input, 'integer overflow')
		}
		tensor.err_uninitialized, memory.err_uninitialized, kernels.err_invalid_view,
		numeric.err_uninitialized {
			errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized value')
		}
		tensor.err_overlap_denied, memory.err_overlap_denied, kernels.err_overlap_denied {
			errors.new_literal(err_overlap_denied, .conflict, 'overlapping views denied')
		}
		tensor.err_out_of_bounds, memory.err_out_of_bounds {
			errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
		}
		tensor.err_allocation_failed, memory.err_allocation_failed {
			errors.new_literal(err_allocation_failed, .unavailable, 'allocation failed')
		}
		tensor.err_limit_exceeded, memory.err_limit_exceeded {
			errors.new_literal(err_limit_exceeded, .limit_exceeded, 'limit exceeded')
		}
		else {
			errors.new_literal(err_invalid_policy, cat, 'lower-layer error')
		}
	}
}

fn round_f64_by_policy(scaled f64, rounding QuantRounding) f64 {
	match rounding {
		.nearest_even {
			return math.round_to_even(scaled)
		}
		.nearest_away {
			t := math.trunc(scaled)
			rem := scaled - t
			if rem >= 0.5 {
				return t + 1.0
			}
			if rem <= -0.5 {
				return t - 1.0
			}
			return t
		}
		.trunc {
			return math.trunc(scaled)
		}
		.unset {
			return scaled
		}
	}
}

fn c_order_advance_i64(shp tensor.Shape, mut coords []i64) bool {
	for i := shp.rank() - 1; i >= 0; i-- {
		coords[i]++
		dim := shp.dim(i) or { return false }
		if coords[i] < dim {
			return true
		}
		coords[i] = 0
	}
	return false
}

fn view_at_coords_f64(v tensor.TensorView[f64], coords []i64) !f64 {
	match v.rank() {
		0 {
			return v.at([]int{}) or { return translate_lower_error(err) }
		}
		1 {
			return v.at_1d(coords[0]) or { return translate_lower_error(err) }
		}
		2 {
			return v.at_2d(coords[0], coords[1]) or { return translate_lower_error(err) }
		}
		3 {
			return v.at_3d(coords[0], coords[1], coords[2]) or {
				return translate_lower_error(err)
			}
		}
		else {
			mut idx := []int{len: v.rank()}
			defer {
				unsafe { idx.free() }
			}
			for i in 0 .. v.rank() {
				idx[i] = int(coords[i])
			}
			return v.at(idx) or { return translate_lower_error(err) }
		}
	}
}

fn view_at_coords_f32(v tensor.TensorView[f32], coords []i64) !f32 {
	match v.rank() {
		0 {
			return v.at([]int{}) or { return translate_lower_error(err) }
		}
		1 {
			return v.at_1d(coords[0]) or { return translate_lower_error(err) }
		}
		2 {
			return v.at_2d(coords[0], coords[1]) or { return translate_lower_error(err) }
		}
		3 {
			return v.at_3d(coords[0], coords[1], coords[2]) or {
				return translate_lower_error(err)
			}
		}
		else {
			mut idx := []int{len: v.rank()}
			defer {
				unsafe { idx.free() }
			}
			for i in 0 .. v.rank() {
				idx[i] = int(coords[i])
			}
			return v.at(idx) or { return translate_lower_error(err) }
		}
	}
}

fn mut_view_set_coords_f64(mut v tensor.TensorMutView[f64], coords []i64, val f64) ! {
	match v.rank() {
		0 {
			v.set([]int{}, val) or { return translate_lower_error(err) }
		}
		1 {
			v.set_1d(coords[0], val) or { return translate_lower_error(err) }
		}
		2 {
			v.set_2d(coords[0], coords[1], val) or { return translate_lower_error(err) }
		}
		3 {
			v.set_3d(coords[0], coords[1], coords[2], val) or {
				return translate_lower_error(err)
			}
		}
		else {
			mut idx := []int{len: v.rank()}
			defer {
				unsafe { idx.free() }
			}
			for i in 0 .. v.rank() {
				idx[i] = int(coords[i])
			}
			v.set(idx, val) or { return translate_lower_error(err) }
		}
	}
}

fn mut_view_set_coords_f32(mut v tensor.TensorMutView[f32], coords []i64, val f32) ! {
	match v.rank() {
		0 {
			v.set([]int{}, val) or { return translate_lower_error(err) }
		}
		1 {
			v.set_1d(coords[0], val) or { return translate_lower_error(err) }
		}
		2 {
			v.set_2d(coords[0], coords[1], val) or { return translate_lower_error(err) }
		}
		3 {
			v.set_3d(coords[0], coords[1], coords[2], val) or {
				return translate_lower_error(err)
			}
		}
		else {
			mut idx := []int{len: v.rank()}
			defer {
				unsafe { idx.free() }
			}
			for i in 0 .. v.rank() {
				idx[i] = int(coords[i])
			}
			v.set(idx, val) or { return translate_lower_error(err) }
		}
	}
}

// QuantDType identifies the integer storage domain of a QuantizedTensor. Zero value .unset fails closed.
pub enum QuantDType {
	unset
	i8
	u8
}

// QuantGranularity selects per-tensor vs per-channel scaling. Zero value .unset fails closed.
pub enum QuantGranularity {
	unset
	per_tensor
	per_channel
}

// QuantSymmetry selects symmetric (zero_point == 0) vs affine quantization. Zero value .unset fails closed.
pub enum QuantSymmetry {
	unset
	symmetric
	affine
}

// QuantRounding selects float-to-integer quantization rounding. Zero value .unset fails closed.
pub enum QuantRounding {
	unset
	nearest_even
	nearest_away
	trunc
}

// QuantScheme declares every quantization policy explicitly with zero hidden defaults.
pub struct QuantScheme {
pub:
	dtype       QuantDType
	granularity QuantGranularity
	symmetry    QuantSymmetry
	rounding    QuantRounding
	nan_policy  kernels.NanPolicy
	axis        int
}

// validate verifies that all scheme policies are set and mutually consistent.
pub fn (s QuantScheme) validate() ! {
	if s.dtype == .unset || s.granularity == .unset || s.symmetry == .unset
		|| s.rounding == .unset || s.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset quantization policy')
	}
	if s.nan_policy != .reject {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'quantization nan_policy must be .reject')
	}
	if s.symmetry == .symmetric && s.dtype == .u8 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'symmetric u8 quantization is unsupported')
	}
	if s.granularity == .per_tensor {
		if s.axis != 0 {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'per_tensor scheme requires axis == 0')
		}
	} else {
		if s.axis < 0 || s.axis >= tensor.max_rank {
			return errors.new_literal(err_invalid_shape, .invalid_input, 'per_channel axis out of range')
		}
	}
}

// symmetric_i8_scheme builds a validated per-tensor symmetric INT8 scheme.
pub fn symmetric_i8_scheme(rounding QuantRounding, nan_policy kernels.NanPolicy) !QuantScheme {
	s := QuantScheme{
		dtype:       .i8
		granularity: .per_tensor
		symmetry:    .symmetric
		rounding:    rounding
		nan_policy:  nan_policy
		axis:        0
	}
	s.validate()!
	return s
}

// affine_i8_scheme builds a validated per-tensor affine INT8 scheme.
pub fn affine_i8_scheme(rounding QuantRounding, nan_policy kernels.NanPolicy) !QuantScheme {
	s := QuantScheme{
		dtype:       .i8
		granularity: .per_tensor
		symmetry:    .affine
		rounding:    rounding
		nan_policy:  nan_policy
		axis:        0
	}
	s.validate()!
	return s
}

// affine_u8_scheme builds a validated per-tensor affine UINT8 scheme.
pub fn affine_u8_scheme(rounding QuantRounding, nan_policy kernels.NanPolicy) !QuantScheme {
	s := QuantScheme{
		dtype:       .u8
		granularity: .per_tensor
		symmetry:    .affine
		rounding:    rounding
		nan_policy:  nan_policy
		axis:        0
	}
	s.validate()!
	return s
}

// per_channel_symmetric_i8_scheme builds a validated per-channel symmetric INT8 scheme along axis.
pub fn per_channel_symmetric_i8_scheme(axis int, rounding QuantRounding, nan_policy kernels.NanPolicy) !QuantScheme {
	s := QuantScheme{
		dtype:       .i8
		granularity: .per_channel
		symmetry:    .symmetric
		rounding:    rounding
		nan_policy:  nan_policy
		axis:        axis
	}
	s.validate()!
	return s
}

// per_channel_affine_u8_scheme builds a validated per-channel affine UINT8 scheme along axis.
pub fn per_channel_affine_u8_scheme(axis int, rounding QuantRounding, nan_policy kernels.NanPolicy) !QuantScheme {
	s := QuantScheme{
		dtype:       .u8
		granularity: .per_channel
		symmetry:    .affine
		rounding:    rounding
		nan_policy:  nan_policy
		axis:        axis
	}
	s.validate()!
	return s
}

// Scale holds a validated strictly positive finite scale, its finite reciprocal, and domain-checked zero point.
// Pure stack value (0 heap allocations). Zero value Scale{} is invalid (is_valid() == false).
pub struct Scale {
	val        f64
	inv        f64
	zero_point i32
	dt         QuantDType
	sym        QuantSymmetry
	valid      bool
}

// new_scale constructs a validated Scale. Fails with err_invalid_scale if value <= 0, non-finite, or 1/value is non-finite.
pub fn new_scale(value f64, zero_point i32, dtype QuantDType, symmetry QuantSymmetry) !Scale {
	if dtype == .unset || symmetry == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset dtype or symmetry')
	}
	if symmetry == .symmetric && dtype == .u8 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'symmetric u8 scale is unsupported')
	}
	if !math.is_finite(value) || value <= 0.0 {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'scale must be strictly positive and finite')
	}
	inv := 1.0 / value
	if !math.is_finite(inv) || inv <= 0.0 {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'scale reciprocal must be finite and positive')
	}
	if symmetry == .symmetric && zero_point != 0 {
		return errors.new_literal(err_invalid_zero_point, .invalid_input, 'symmetric scale requires zero_point == 0')
	}
	if dtype == .i8 && (zero_point < -128 || zero_point > 127) {
		return errors.new_literal(err_invalid_zero_point, .invalid_input, 'i8 zero_point out of [-128, 127]')
	}
	if dtype == .u8 && (zero_point < 0 || zero_point > 255) {
		return errors.new_literal(err_invalid_zero_point, .invalid_input, 'u8 zero_point out of [0, 255]')
	}
	return Scale{
		val:        value
		inv:        inv
		zero_point: zero_point
		dt:         dtype
		sym:        symmetry
		valid:      true
	}
}

// is_valid reports whether s holds a validated positive finite scale.
pub fn (s Scale) is_valid() bool {
	return s.valid
}

// value returns the strictly positive scale factor (0.0 if invalid).
pub fn (s Scale) value() f64 {
	return if s.valid { s.val } else { 0.0 }
}

// inv_value returns the validated finite reciprocal 1.0 / scale (0.0 if invalid).
pub fn (s Scale) inv_value() f64 {
	return if s.valid { s.inv } else { 0.0 }
}

// zero_point returns the quantized zero point (0 if invalid).
pub fn (s Scale) zero_point() i32 {
	return if s.valid { s.zero_point } else { 0 }
}

// dtype returns the target QuantDType (.unset if invalid).
pub fn (s Scale) dtype() QuantDType {
	return if s.valid { s.dt } else { .unset }
}

// symmetry returns the QuantSymmetry (.unset if invalid).
pub fn (s Scale) symmetry() QuantSymmetry {
	return if s.valid { s.sym } else { .unset }
}

// qmin returns the minimum representable quantized integer for s (0 if invalid).
pub fn (s Scale) qmin() i32 {
	if !s.valid {
		return 0
	}
	if s.dt == .u8 {
		return 0
	}
	return if s.sym == .symmetric { i32(-127) } else { i32(-128) }
}

// qmax returns the maximum representable quantized integer for s (0 if invalid).
pub fn (s Scale) qmax() i32 {
	if !s.valid {
		return 0
	}
	return if s.dt == .u8 { i32(255) } else { i32(127) }
}

// quantize_scalar maps a finite f64 into s's clamped quantized integer domain via IEEE division
// (x / scale), rounded before adding zero_point and clamped in f64 before casting to i32.
// Requires nan_policy == .reject (.unset and .propagate fail closed with err_invalid_policy).
pub fn (s Scale) quantize_scalar(x f64, rounding QuantRounding, nan_policy kernels.NanPolicy) !i32 {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized scale')
	}
	if rounding == .unset || nan_policy != .reject {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'invalid rounding or nan_policy')
	}
	if !math.is_finite(x) {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input')
	}
	scaled := x / s.val
	if !math.is_finite(scaled) {
		return if scaled > 0.0 { s.qmax() } else { s.qmin() }
	}
	rounded := round_f64_by_policy(scaled, rounding)
	mut shifted := rounded + f64(s.zero_point)
	qmin_f := f64(s.qmin())
	qmax_f := f64(s.qmax())
	if shifted < qmin_f {
		shifted = qmin_f
	} else if shifted > qmax_f {
		shifted = qmax_f
	}
	if !math.is_nan(shifted) && !math.is_inf(shifted, 0) && shifted >= qmin_f && shifted <= qmax_f {
		return i32(shifted)
	}
	return s.qmin()
}

// dequantize_scalar maps a quantized integer q in [qmin, qmax] back to f64: (q - zero_point) * scale.
pub fn (s Scale) dequantize_scalar(q i32) !f64 {
	if !s.valid {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized scale')
	}
	if q < s.qmin() || q > s.qmax() {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'quantized value out of bounds')
	}
	return (f64(q) - f64(s.zero_point)) * s.val
}

// QuantParams owns per-tensor (1) or per-channel (C) validated Scale entries in memory.Buffer[Scale].
// Zero value QuantParams{} is invalid (is_valid() == false). Call destroy() idempotently under -gc none.
pub struct QuantParams {
mut:
	scales memory.Buffer[Scale]
	gran   QuantGranularity
	ax     int
	dt     QuantDType
	sym    QuantSymmetry
	valid  bool
}

// per_tensor_params constructs single-scale QuantParams from a validated Scale.
pub fn per_tensor_params(s Scale) !QuantParams {
	if !s.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized scale')
	}
	mut buf := memory.buffer[Scale](1) or { return translate_lower_error(err) }
	mut ok := false
	defer {
		if !ok {
			buf.destroy()
		}
	}
	buf.set(0, s) or { return translate_lower_error(err) }
	ok = true
	return QuantParams{
		scales: buf
		gran:   .per_tensor
		ax:     0
		dt:     s.dtype()
		sym:    s.symmetry()
		valid:  true
	}
}

// per_channel_params constructs per-channel QuantParams along axis from non-empty homogeneous scales.
pub fn per_channel_params(axis int, scales []Scale) !QuantParams {
	if axis < 0 || axis >= tensor.max_rank {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'per_channel axis out of bounds')
	}
	if scales.len == 0 {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'per_channel scales must be non-empty')
	}
	first := scales[0]
	if !first.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized scale in per_channel_params')
	}
	for s in scales {
		if !s.is_valid() {
			return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized scale in per_channel_params')
		}
		if s.dtype() != first.dtype() || s.symmetry() != first.symmetry() {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'heterogeneous scales in per_channel_params')
		}
	}
	mut buf := memory.buffer[Scale](scales.len) or { return translate_lower_error(err) }
	mut ok := false
	defer {
		if !ok {
			buf.destroy()
		}
	}
	for i, s in scales {
		buf.set(i, s) or { return translate_lower_error(err) }
	}
	ok = true
	return QuantParams{
		scales: buf
		gran:   .per_channel
		ax:     axis
		dt:     first.dtype()
		sym:    first.symmetry()
		valid:  true
	}
}

// destroy releases owned scale storage idempotently under -gc none.
pub fn (mut p QuantParams) destroy() {
	if p.valid {
		p.scales.destroy()
	}
	p = QuantParams{}
}

// clone allocates an independent copy of p.
pub fn (p &QuantParams) clone() !QuantParams {
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quant params')
	}
	cloned := p.scales.clone() or { return translate_lower_error(err) }
	return QuantParams{
		scales: cloned
		gran:   p.gran
		ax:     p.ax
		dt:     p.dt
		sym:    p.sym
		valid:  true
	}
}

// is_valid reports whether p owns live validated parameters.
pub fn (p &QuantParams) is_valid() bool {
	return p.valid && p.scales.is_valid()
}

// granularity returns .per_tensor or .per_channel (.unset if invalid).
pub fn (p &QuantParams) granularity() QuantGranularity {
	return if p.valid { p.gran } else { .unset }
}

// axis returns the quantization channel axis (0 for per-tensor or invalid).
pub fn (p &QuantParams) axis() int {
	return if p.valid { p.ax } else { 0 }
}

// channel_count returns the number of stored scales (0 if invalid).
pub fn (p &QuantParams) channel_count() int {
	return if p.valid { p.scales.len() } else { 0 }
}

// dtype returns the shared QuantDType of p's scales (.unset if invalid).
pub fn (p &QuantParams) dtype() QuantDType {
	return if p.valid { p.dt } else { .unset }
}

// symmetry returns the shared QuantSymmetry of p's scales (.unset if invalid).
pub fn (p &QuantParams) symmetry() QuantSymmetry {
	return if p.valid { p.sym } else { .unset }
}

// scale_at returns the validated Scale for channel ch.
pub fn (p &QuantParams) scale_at(ch int) !Scale {
	if !p.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quant params')
	}
	if ch < 0 || ch >= p.scales.len() {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'channel index out of bounds')
	}
	return p.scales.at(ch) or { return translate_lower_error(err) }
}

// QuantizedTensor owns compact row-major quantized bytes alongside shape and QuantParams.
// Zero value QuantizedTensor{} is invalid (is_valid() == false). Call destroy() idempotently under -gc none.
pub struct QuantizedTensor {
mut:
	buf     memory.Buffer[u8]
	has_buf bool
	shp     tensor.Shape
	prm     QuantParams
	sch     QuantScheme
	valid   bool
}

fn validate_scheme_params_shape(shape tensor.Shape, params &QuantParams, scheme QuantScheme) ! {
	scheme.validate()!
	if !shape.is_valid() {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'invalid shape')
	}
	if !params.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quant params')
	}
	if params.dtype() != scheme.dtype || params.symmetry() != scheme.symmetry
		|| params.granularity() != scheme.granularity || params.axis() != scheme.axis {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'params do not match scheme')
	}
	if scheme.granularity == .per_channel {
		if shape.rank() <= 0 || scheme.axis >= shape.rank() {
			return errors.new_literal(err_invalid_shape, .invalid_input, 'per_channel axis out of shape rank')
		}
		ch_dim := shape.dim(scheme.axis) or { return translate_lower_error(err) }
		if ch_dim != i64(params.channel_count()) {
			return errors.new_literal(err_invalid_shape, .invalid_input, 'per_channel dimension mismatch')
		}
	}
	if shape.numel() > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'quantized tensor element count exceeds max_int')
	}
}

fn quantized_tensor_from_u8_slice(tmp []u8, shp tensor.Shape, params &QuantParams, scheme QuantScheme) !QuantizedTensor {
	if tmp.len == 0 {
		cloned_params := params.clone()!
		return QuantizedTensor{
			has_buf: false
			shp:     shp
			prm:     cloned_params
			sch:     scheme
			valid:   true
		}
	}
	mut buf := memory.buffer[u8](tmp.len) or { return translate_lower_error(err) }
	for i, b in tmp {
		buf.set(i, b) or {
			buf.destroy()
			return translate_lower_error(err)
		}
	}
	cloned_params := params.clone() or {
		buf.destroy()
		return err
	}
	return QuantizedTensor{
		buf:     buf
		has_buf: true
		shp:     shp
		prm:     cloned_params
		sch:     scheme
		valid:   true
	}
}

// quantize_f64 quantizes a CPU TensorView[f64] using explicit params and scheme into an owned QuantizedTensor.
// Verifies params match scheme (dtype, symmetry, granularity, axis) and deep-copies params into the returned owner.
pub fn quantize_f64(v tensor.TensorView[f64], params &QuantParams, scheme QuantScheme) !QuantizedTensor {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU view unsupported')
	}
	shp := v.shape()
	validate_scheme_params_shape(shp, params, scheme)!
	n := shp.numel()
	if n == 0 {
		return quantized_tensor_from_u8_slice([]u8{}, shp, params, scheme)
	}
	mut tmp := []u8{len: int(n)}
	mut coords := []i64{len: shp.rank()}
	per_tensor_scale := if scheme.granularity == .per_tensor {
		params.scale_at(0) or {
			unsafe {
				coords.free()
				tmp.free()
			}
			return err
		}
	} else {
		Scale{}
	}
	mut flat := 0
	for {
		val := view_at_coords_f64(v, coords) or {
			unsafe {
				coords.free()
				tmp.free()
			}
			return err
		}
		sc := if scheme.granularity == .per_tensor {
			per_tensor_scale
		} else {
			params.scale_at(int(coords[scheme.axis])) or {
				unsafe {
					coords.free()
					tmp.free()
				}
				return err
			}
		}
		q := sc.quantize_scalar(val, scheme.rounding, scheme.nan_policy) or {
			unsafe {
				coords.free()
				tmp.free()
			}
			return err
		}
		tmp[flat] = if scheme.dtype == .i8 { u8(i8(q)) } else { u8(q) }
		flat++
		if !c_order_advance_i64(shp, mut coords) {
			break
		}
	}
	unsafe { coords.free() }
	res := quantized_tensor_from_u8_slice(tmp, shp, params, scheme) or {
		unsafe { tmp.free() }
		return err
	}
	unsafe { tmp.free() }
	return res
}

// quantize_f32 quantizes a CPU TensorView[f32] using explicit params and scheme into an owned QuantizedTensor.
pub fn quantize_f32(v tensor.TensorView[f32], params &QuantParams, scheme QuantScheme) !QuantizedTensor {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU view unsupported')
	}
	shp := v.shape()
	validate_scheme_params_shape(shp, params, scheme)!
	n := shp.numel()
	if n == 0 {
		return quantized_tensor_from_u8_slice([]u8{}, shp, params, scheme)
	}
	mut tmp := []u8{len: int(n)}
	mut coords := []i64{len: shp.rank()}
	per_tensor_scale := if scheme.granularity == .per_tensor {
		params.scale_at(0) or {
			unsafe {
				coords.free()
				tmp.free()
			}
			return err
		}
	} else {
		Scale{}
	}
	mut flat := 0
	for {
		val := f64(view_at_coords_f32(v, coords) or {
			unsafe {
				coords.free()
				tmp.free()
			}
			return err
		})
		sc := if scheme.granularity == .per_tensor {
			per_tensor_scale
		} else {
			params.scale_at(int(coords[scheme.axis])) or {
				unsafe {
					coords.free()
					tmp.free()
				}
				return err
			}
		}
		q := sc.quantize_scalar(val, scheme.rounding, scheme.nan_policy) or {
			unsafe {
				coords.free()
				tmp.free()
			}
			return err
		}
		tmp[flat] = if scheme.dtype == .i8 { u8(i8(q)) } else { u8(q) }
		flat++
		if !c_order_advance_i64(shp, mut coords) {
			break
		}
	}
	unsafe { coords.free() }
	res := quantized_tensor_from_u8_slice(tmp, shp, params, scheme) or {
		unsafe { tmp.free() }
		return err
	}
	unsafe { tmp.free() }
	return res
}

// from_raw_i8 wraps a copied []i8 payload with validated shape, params, and i8 scheme.
pub fn from_raw_i8(data []i8, shape tensor.Shape, params &QuantParams, scheme QuantScheme) !QuantizedTensor {
	validate_scheme_params_shape(shape, params, scheme)!
	if scheme.dtype != .i8 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'from_raw_i8 requires .i8 scheme')
	}
	n := shape.numel()
	if u64(data.len) != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'data length does not match shape numel')
	}
	if scheme.symmetry == .symmetric {
		for v in data {
			if v < i8(-127) {
				return errors.new_literal(err_out_of_bounds, .invalid_input, 'symmetric i8 value out of [-127, 127] range')
			}
		}
	}
	mut cloned_params := params.clone()!
	mut buf := memory.Buffer[u8]{}
	mut has_buf := false
	mut ok := false
	defer {
		if !ok {
			if has_buf {
				buf.destroy()
			}
			cloned_params.destroy()
		}
	}
	if n > 0 {
		buf = memory.buffer[u8](int(n)) or { return translate_lower_error(err) }
		has_buf = true
		for i, v in data {
			buf.set(i, u8(v)) or { return translate_lower_error(err) }
		}
	}
	ok = true
	return QuantizedTensor{
		buf:     buf
		has_buf: has_buf
		shp:     shape
		prm:     cloned_params
		sch:     scheme
		valid:   true
	}
}

// from_raw_u8 wraps a copied []u8 payload with validated shape, params, and u8 scheme.
pub fn from_raw_u8(data []u8, shape tensor.Shape, params &QuantParams, scheme QuantScheme) !QuantizedTensor {
	validate_scheme_params_shape(shape, params, scheme)!
	if scheme.dtype != .u8 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'from_raw_u8 requires .u8 scheme')
	}
	n := shape.numel()
	if u64(data.len) != n {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'data length does not match shape numel')
	}
	mut cloned_params := params.clone()!
	mut buf := memory.Buffer[u8]{}
	mut has_buf := false
	mut ok := false
	defer {
		if !ok {
			if has_buf {
				buf.destroy()
			}
			cloned_params.destroy()
		}
	}
	if n > 0 {
		buf = memory.buffer[u8](int(n)) or { return translate_lower_error(err) }
		has_buf = true
		for i, v in data {
			buf.set(i, v) or { return translate_lower_error(err) }
		}
	}
	ok = true
	return QuantizedTensor{
		buf:     buf
		has_buf: has_buf
		shp:     shape
		prm:     cloned_params
		sch:     scheme
		valid:   true
	}
}

// destroy releases owned payload and QuantParams idempotently under -gc none.
pub fn (mut q QuantizedTensor) destroy() {
	if q.has_buf {
		q.buf.destroy()
	}
	q.prm.destroy()
	q = QuantizedTensor{}
}

// clone allocates an independent owned copy of q.
pub fn (q &QuantizedTensor) clone() !QuantizedTensor {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	mut cloned_params := q.prm.clone()!
	mut buf := memory.Buffer[u8]{}
	mut has_buf := false
	mut ok := false
	defer {
		if !ok {
			if has_buf {
				buf.destroy()
			}
			cloned_params.destroy()
		}
	}
	if q.has_buf {
		buf = q.buf.clone() or { return translate_lower_error(err) }
		has_buf = true
	}
	ok = true
	return QuantizedTensor{
		buf:     buf
		has_buf: has_buf
		shp:     q.shp
		prm:     cloned_params
		sch:     q.sch
		valid:   true
	}
}

// is_valid reports whether q owns a live validated quantized tensor.
pub fn (q &QuantizedTensor) is_valid() bool {
	return q.valid && q.shp.is_valid() && q.prm.is_valid()
}

// shape returns the logical Shape of q.
pub fn (q &QuantizedTensor) shape() tensor.Shape {
	return if q.valid { q.shp } else { tensor.Shape{} }
}

// numel returns the logical element count of q.
pub fn (q &QuantizedTensor) numel() u64 {
	return if q.valid { q.shp.numel() } else { 0 }
}

// dtype returns the quantized storage QuantDType (.unset if invalid).
pub fn (q &QuantizedTensor) dtype() QuantDType {
	return if q.valid { q.sch.dtype } else { .unset }
}

// scheme returns the QuantScheme attached to q.
pub fn (q &QuantizedTensor) scheme() QuantScheme {
	return if q.valid { q.sch } else { QuantScheme{} }
}

// granularity returns the QuantGranularity of q's parameters.
pub fn (q &QuantizedTensor) granularity() QuantGranularity {
	return if q.valid { q.prm.granularity() } else { .unset }
}

// channel_count returns the number of scales in q's parameters.
pub fn (q &QuantizedTensor) channel_count() int {
	return if q.valid { q.prm.channel_count() } else { 0 }
}

// scale_at returns the validated Scale for channel ch.
pub fn (q &QuantizedTensor) scale_at(ch int) !Scale {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	return q.prm.scale_at(ch)
}

fn (q &QuantizedTensor) flat_index_of(indices []int) !int {
	if indices.len != q.shp.rank() {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'index rank mismatch')
	}
	mut flat := i64(0)
	for i in 0 .. q.shp.rank() {
		dim := q.shp.dim(i) or { return translate_lower_error(err) }
		idx := i64(indices[i])
		if idx < 0 || idx >= dim {
			return errors.new_literal(err_out_of_bounds, .invalid_input, 'index out of bounds')
		}
		flat = flat * dim + idx
	}
	return int(flat)
}

// at_i8 returns the signed quantized element at multi-index indices (requires dtype == .i8).
pub fn (q &QuantizedTensor) at_i8(indices []int) !i8 {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	if q.sch.dtype != .i8 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'at_i8 requires .i8 dtype')
	}
	flat := q.flat_index_of(indices)!
	b := q.buf.at(flat) or { return translate_lower_error(err) }
	return i8(b)
}

// at_u8 returns the unsigned quantized element at multi-index indices (requires dtype == .u8).
pub fn (q &QuantizedTensor) at_u8(indices []int) !u8 {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	if q.sch.dtype != .u8 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'at_u8 requires .u8 dtype')
	}
	flat := q.flat_index_of(indices)!
	return q.buf.at(flat) or { return translate_lower_error(err) }
}

// at_raw_i64 returns the quantized integer value at C-order flat_index widened to i64
// (0 slice allocs and avoids V 0.5.3 narrow-scalar Result memdup vlang/v#33658).
pub fn (q &QuantizedTensor) at_raw_i64(flat_index u64) !i64 {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	if flat_index >= q.numel() {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'flat_index out of bounds')
	}
	b := q.buf.at(int(flat_index)) or { return translate_lower_error(err) }
	return if q.sch.dtype == .i8 { i64(i8(b)) } else { i64(b) }
}

// dequantize_at returns the dequantized f64 value at multi-index indices.
pub fn (q &QuantizedTensor) dequantize_at(indices []int) !f64 {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	flat := q.flat_index_of(indices)!
	ch := if q.sch.granularity == .per_tensor { 0 } else { indices[q.sch.axis] }
	sc := q.prm.scale_at(ch)!
	b := q.buf.at(flat) or { return translate_lower_error(err) }
	q_i32 := if q.sch.dtype == .i8 { i32(i8(b)) } else { i32(b) }
	return sc.dequantize_scalar(q_i32)
}

// dequantize_into_f64 writes dequantized f64 values into dst (error-atomic on mismatch/invalidity).
pub fn (q &QuantizedTensor) dequantize_into_f64(mut dst tensor.TensorMutView[f64]) ! {
	if !q.is_valid() || !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor or destination')
	}
	if !dst.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU destination unsupported')
	}
	if !q.shp.equals(dst.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'destination shape mismatch')
	}
	if q.numel() == 0 {
		return
	}
	mut coords := []i64{len: q.shp.rank()}
	defer {
		unsafe { coords.free() }
	}
	per_tensor_scale := if q.sch.granularity == .per_tensor {
		q.prm.scale_at(0)!
	} else {
		Scale{}
	}
	// Preflight all dequantized f64 values before mutating dst for strict error atomicity.
	mut flat := 0
	for {
		sc := if q.sch.granularity == .per_tensor {
			per_tensor_scale
		} else {
			q.prm.scale_at(int(coords[q.sch.axis]))!
		}
		b := q.buf.at(flat) or { return translate_lower_error(err) }
		q_i32 := if q.sch.dtype == .i8 { i32(i8(b)) } else { i32(b) }
		val := sc.dequantize_scalar(q_i32)!
		if !math.is_finite(val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dequantized f64 value')
		}
		flat++
		if !c_order_advance_i64(q.shp, mut coords) {
			break
		}
	}
	for i in 0 .. coords.len {
		coords[i] = 0
	}
	flat = 0
	for {
		sc := if q.sch.granularity == .per_tensor {
			per_tensor_scale
		} else {
			q.prm.scale_at(int(coords[q.sch.axis]))!
		}
		b := q.buf.at(flat) or { return translate_lower_error(err) }
		q_i32 := if q.sch.dtype == .i8 { i32(i8(b)) } else { i32(b) }
		val := sc.dequantize_scalar(q_i32)!
		mut_view_set_coords_f64(mut dst, coords, val)!
		flat++
		if !c_order_advance_i64(q.shp, mut coords) {
			break
		}
	}
}

// dequantize_into_f32 writes dequantized f32 values into dst (error-atomic on mismatch/invalidity/overflow).
pub fn (q &QuantizedTensor) dequantize_into_f32(mut dst tensor.TensorMutView[f32]) ! {
	if !q.is_valid() || !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor or destination')
	}
	if !dst.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU destination unsupported')
	}
	if !q.shp.equals(dst.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'destination shape mismatch')
	}
	if q.numel() == 0 {
		return
	}
	mut coords := []i64{len: q.shp.rank()}
	defer {
		unsafe { coords.free() }
	}
	per_tensor_scale := if q.sch.granularity == .per_tensor {
		q.prm.scale_at(0)!
	} else {
		Scale{}
	}
	// Preflight all dequantized f32 values before mutating dst for strict error atomicity.
	mut flat := 0
	for {
		sc := if q.sch.granularity == .per_tensor {
			per_tensor_scale
		} else {
			q.prm.scale_at(int(coords[q.sch.axis]))!
		}
		b := q.buf.at(flat) or { return translate_lower_error(err) }
		q_i32 := if q.sch.dtype == .i8 { i32(i8(b)) } else { i32(b) }
		val64 := sc.dequantize_scalar(q_i32)!
		val32 := f32(val64)
		if !math.is_finite(val64) || !math.is_finite(f64(val32)) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite dequantized f32 value')
		}
		flat++
		if !c_order_advance_i64(q.shp, mut coords) {
			break
		}
	}
	for i in 0 .. coords.len {
		coords[i] = 0
	}
	flat = 0
	for {
		sc := if q.sch.granularity == .per_tensor {
			per_tensor_scale
		} else {
			q.prm.scale_at(int(coords[q.sch.axis]))!
		}
		b := q.buf.at(flat) or { return translate_lower_error(err) }
		q_i32 := if q.sch.dtype == .i8 { i32(i8(b)) } else { i32(b) }
		val := f32(sc.dequantize_scalar(q_i32)!)
		mut_view_set_coords_f32(mut dst, coords, val)!
		flat++
		if !c_order_advance_i64(q.shp, mut coords) {
			break
		}
	}
}

// dequantize_f64 allocates a contiguous row-major Tensor[f64] containing dequantized values of q.
pub fn (q &QuantizedTensor) dequantize_f64() !tensor.Tensor[f64] {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	mut t := tensor.zeros[f64](q.shp, .row_major) or { return translate_lower_error(err) }
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	mut mv := t.as_mut_view() or { return translate_lower_error(err) }
	q.dequantize_into_f64(mut mv)!
	ok = true
	return t
}
