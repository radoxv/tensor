module quantized

import base.errors
import kernels.numeric
import math
import tensor

// CalibrationMethod selects how quantization range is fitted from samples. Zero value .unset fails closed.
pub enum CalibrationMethod {
	unset
	absmax
	minmax
	percentile
	mse_grid
}

// CalibrationConfig declares all calibration parameters explicitly with zero hidden defaults.
// min_scale must be strictly positive and finite (with finite 1.0 / min_scale) as the all-zero range floor.
pub struct CalibrationConfig {
pub:
	method        CalibrationMethod
	scheme        QuantScheme
	min_scale     f64
	percentile_lo f64
	percentile_hi f64
	grid_steps    int
}

// validate verifies method, scheme (requiring nan_policy == .reject), positive finite min_scale,
// percentile bounds [0, 100] with lo < hi, and grid_steps in [2, 1024].
pub fn (c CalibrationConfig) validate() ! {
	if c.method == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset calibration method')
	}
	c.scheme.validate()!
	if !math.is_finite(c.min_scale) || c.min_scale <= 0.0 {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'min_scale must be strictly positive and finite')
	}
	inv_min := 1.0 / c.min_scale
	if !math.is_finite(inv_min) || inv_min <= 0.0 {
		return errors.new_literal(err_invalid_scale, .invalid_input, '1 / min_scale must be positive and finite')
	}
	if c.method == .percentile {
		if !math.is_finite(c.percentile_lo) || !math.is_finite(c.percentile_hi)
			|| c.percentile_lo < 0.0 || c.percentile_hi > 100.0
			|| c.percentile_lo >= c.percentile_hi {
			return errors.new_literal(err_invalid_calibration, .invalid_input, 'invalid percentile bounds')
		}
	}
	if c.method == .mse_grid {
		if c.grid_steps < 2 || c.grid_steps > 1024 {
			return errors.new_literal(err_invalid_calibration, .invalid_input, 'grid_steps must be in [2, 1024]')
		}
	}
}

// CalibrationReport captures the measured round-trip quantization error over the calibration samples.
pub struct CalibrationReport {
pub:
	sample_count  u64
	clipped_count u64
	min_val       f64
	max_val       f64
	max_abs_error f64
	mse           f64
	rmse          f64
	sqnr_db       f64
}

fn heapsort_f64_inplace(mut a []f64) {
	n := a.len
	if n <= 1 {
		return
	}
	// Build max-heap
	for start := n / 2 - 1; start >= 0; start-- {
		mut root := start
		for {
			left := 2 * root + 1
			if left >= n {
				break
			}
			mut swap_idx := root
			if a[swap_idx] < a[left] {
				swap_idx = left
			}
			right := left + 1
			if right < n && a[swap_idx] < a[right] {
				swap_idx = right
			}
			if swap_idx == root {
				break
			}
			tmp := a[root]
			a[root] = a[swap_idx]
			a[swap_idx] = tmp
			root = swap_idx
		}
	}
	// Extract elements
	for end := n - 1; end > 0; end-- {
		tmp := a[0]
		a[0] = a[end]
		a[end] = tmp
		mut root := 0
		for {
			left := 2 * root + 1
			if left >= end {
				break
			}
			mut swap_idx := root
			if a[swap_idx] < a[left] {
				swap_idx = left
			}
			right := left + 1
			if right < end && a[swap_idx] < a[right] {
				swap_idx = right
			}
			if swap_idx == root {
				break
			}
			t := a[root]
			a[root] = a[swap_idx]
			a[swap_idx] = t
			root = swap_idx
		}
	}
}

fn percentile_linear(sorted []f64, p f64) f64 {
	n := sorted.len
	if n == 1 {
		return sorted[0]
	}
	idx := (p / 100.0) * f64(n - 1)
	lo_i := int(math.floor(idx))
	hi_i := int(math.ceil(idx))
	if lo_i == hi_i {
		return sorted[lo_i]
	}
	frac := idx - f64(lo_i)
	return sorted[lo_i] * (1.0 - frac) + sorted[hi_i] * frac
}

fn fit_range_to_scale(lo_in f64, hi_in f64, absmax_in f64, cfg CalibrationConfig) !Scale {
	if cfg.scheme.symmetry == .symmetric {
		s_val := math.max(absmax_in / 127.0, cfg.min_scale)
		return new_scale(s_val, 0, cfg.scheme.dtype, .symmetric)
	}
	// Affine: zero-preserving range [min(lo, 0), max(hi, 0)]
	lo := if lo_in < 0.0 { lo_in } else { 0.0 }
	hi := if hi_in > 0.0 { hi_in } else { 0.0 }
	qmin := if cfg.scheme.dtype == .u8 { i32(0) } else { i32(-128) }
	qmax := if cfg.scheme.dtype == .u8 { i32(255) } else { i32(127) }
	if hi == lo {
		return new_scale(cfg.min_scale, 0, cfg.scheme.dtype, .affine)
	}
	qrange := f64(qmax - qmin)
	s_val := math.max((hi - lo) / qrange, cfg.min_scale)
	mut zp_f := math.round_to_even(f64(qmin) - lo / s_val)
	if zp_f < f64(qmin) {
		zp_f = f64(qmin)
	} else if zp_f > f64(qmax) {
		zp_f = f64(qmax)
	}
	mut zp_i := qmin
	if !math.is_nan(zp_f) && !math.is_inf(zp_f, 0) && zp_f >= f64(qmin) && zp_f <= f64(qmax) {
		zp_i = i32(zp_f)
	}
	return new_scale(s_val, zp_i, cfg.scheme.dtype, .affine)
}

fn measure_mse_sum(samples []f64, sc Scale, rounding QuantRounding) !f64 {
	mut mse_acc := numeric.new_accumulator(.reject) or { return translate_lower_error(err) }
	for x in samples {
		q := sc.quantize_scalar(x, rounding, .reject)!
		dq := sc.dequantize_scalar(q)!
		diff := dq - x
		mse_acc.add(diff * diff) or { return translate_lower_error(err) }
	}
	return mse_acc.sum() or { return translate_lower_error(err) }
}

fn fit_scale_from_f64(samples []f64, cfg CalibrationConfig) !Scale {
	if samples.len == 0 {
		return errors.new_literal(err_invalid_calibration, .invalid_input, 'empty calibration samples')
	}
	mut min_v := samples[0]
	mut max_v := samples[0]
	for x in samples {
		if !math.is_finite(x) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite calibration sample')
		}
		if x < min_v {
			min_v = x
		}
		if x > max_v {
			max_v = x
		}
	}
	absmax := math.max(math.abs(min_v), math.abs(max_v))
	match cfg.method {
		.absmax {
			return fit_range_to_scale(-absmax, absmax, absmax, cfg)
		}
		.minmax {
			return fit_range_to_scale(min_v, max_v, absmax, cfg)
		}
		.percentile {
			mut sorted := []f64{len: samples.len}
			defer {
				unsafe { sorted.free() }
			}
			for i, x in samples {
				sorted[i] = x
			}
			heapsort_f64_inplace(mut sorted)
			p_lo := percentile_linear(sorted, cfg.percentile_lo)
			p_hi := percentile_linear(sorted, cfg.percentile_hi)
			p_absmax := math.max(math.abs(p_lo), math.abs(p_hi))
			return fit_range_to_scale(p_lo, p_hi, p_absmax, cfg)
		}
		.mse_grid {
			mut best_scale := Scale{}
			mut best_mse := 0.0
			for k in 0 .. cfg.grid_steps {
				factor := 0.5 + 0.5 * f64(k) / f64(cfg.grid_steps - 1)
				cand := fit_range_to_scale(min_v * factor, max_v * factor, absmax * factor,
					cfg)!
				cand_mse := measure_mse_sum(samples, cand, cfg.scheme.rounding)!
				if k == 0 || cand_mse <= best_mse {
					best_mse = cand_mse
					best_scale = cand
				}
			}
			return best_scale
		}
		.unset {
			return errors.new_literal(err_invalid_policy, .invalid_input, 'unset calibration method')
		}
	}
}

fn build_report_from_f64(samples []f64, sc Scale, rounding QuantRounding) !CalibrationReport {
	mut min_v := samples[0]
	mut max_v := samples[0]
	mut max_abs_error := 0.0
	mut clipped := u64(0)
	mut mse_acc := numeric.new_accumulator(.reject) or { return translate_lower_error(err) }
	mut sig_acc := numeric.new_accumulator(.reject) or { return translate_lower_error(err) }
	qmin_f := f64(sc.qmin())
	qmax_f := f64(sc.qmax())
	for x in samples {
		if x < min_v {
			min_v = x
		}
		if x > max_v {
			max_v = x
		}
		scaled := x / sc.value()
		if !math.is_finite(scaled) {
			clipped++
		} else {
			rounded := round_f64_by_policy(scaled, rounding)
			shifted := rounded + f64(sc.zero_point())
			if shifted < qmin_f || shifted > qmax_f {
				clipped++
			}
		}
		q := sc.quantize_scalar(x, rounding, .reject)!
		dq := sc.dequantize_scalar(q)!
		err_abs := math.abs(dq - x)
		if err_abs > max_abs_error {
			max_abs_error = err_abs
		}
		mse_acc.add(err_abs * err_abs) or { return translate_lower_error(err) }
		sig_acc.add(x * x) or { return translate_lower_error(err) }
	}
	mse_sum := mse_acc.sum() or { return translate_lower_error(err) }
	sig_sum := sig_acc.sum() or { return translate_lower_error(err) }
	n_f := f64(samples.len)
	mse := mse_sum / n_f
	rmse := math.sqrt(mse)
	sqnr_db := if mse_sum == 0.0 {
		if sig_sum > 0.0 {
			math.inf(1)
		} else {
			0.0
		}
	} else {
		10.0 * math.log10(sig_sum / mse_sum)
	}
	return CalibrationReport{
		sample_count:  u64(samples.len)
		clipped_count: clipped
		min_val:       min_v
		max_val:       max_v
		max_abs_error: max_abs_error
		mse:           mse
		rmse:          rmse
		sqnr_db:       sqnr_db
	}
}

// calibrate_f64 fits a validated Scale and measures quantization error over non-empty f64 samples.
pub fn calibrate_f64(samples []f64, cfg CalibrationConfig) !(Scale, CalibrationReport) {
	cfg.validate()!
	if cfg.scheme.granularity != .per_tensor {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'calibrate_f64 requires per_tensor scheme')
	}
	if samples.len == 0 {
		return errors.new_literal(err_invalid_calibration, .invalid_input, 'empty calibration samples')
	}
	sc := fit_scale_from_f64(samples, cfg)!
	rep := build_report_from_f64(samples, sc, cfg.scheme.rounding)!
	return sc, rep
}

// calibrate_f32 fits a validated Scale and measures quantization error over non-empty f32 samples.
pub fn calibrate_f32(samples []f32, cfg CalibrationConfig) !(Scale, CalibrationReport) {
	cfg.validate()!
	if cfg.scheme.granularity != .per_tensor {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'calibrate_f32 requires per_tensor scheme')
	}
	if samples.len == 0 {
		return errors.new_literal(err_invalid_calibration, .invalid_input, 'empty calibration samples')
	}
	mut f64_samples := []f64{len: samples.len}
	defer {
		unsafe { f64_samples.free() }
	}
	for i, x in samples {
		f64_samples[i] = f64(x)
	}
	sc := fit_scale_from_f64(f64_samples, cfg)!
	rep := build_report_from_f64(f64_samples, sc, cfg.scheme.rounding)!
	return sc, rep
}

fn c_order_advance_except_axis(shp tensor.Shape, fixed_axis int, mut coords []i64) bool {
	for i := shp.rank() - 1; i >= 0; i-- {
		if i == fixed_axis {
			continue
		}
		coords[i]++
		dim := shp.dim(i) or { return false }
		if coords[i] < dim {
			return true
		}
		coords[i] = 0
	}
	return false
}

// calibrate_tensor_f64 fits per-tensor or per-channel QuantParams and measured error over a CPU TensorView[f64].
pub fn calibrate_tensor_f64(v tensor.TensorView[f64], cfg CalibrationConfig) !(QuantParams, CalibrationReport) {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU view unsupported')
	}
	cfg.validate()!
	if v.is_empty() {
		return errors.new_literal(err_invalid_calibration, .invalid_input, 'empty tensor for calibration')
	}
	shp := v.shape()
	n := shp.numel()
	if cfg.scheme.granularity == .per_tensor {
		n_u := check_scratch_cap(n, u64(sizeof(f64)))!
		mut flat := []f64{len: int(n_u)}
		defer {
			unsafe { flat.free() }
		}
		mut coords := []i64{len: shp.rank()}
		defer {
			unsafe { coords.free() }
		}
		mut idx := 0
		for {
			flat[idx] = view_at_coords_f64(v, coords)!
			idx++
			if !c_order_advance_i64(shp, mut coords) {
				break
			}
		}
		sc := fit_scale_from_f64(flat, cfg)!
		rep := build_report_from_f64(flat, sc, cfg.scheme.rounding)!
		params := per_tensor_params(sc)!
		return params, rep
	}
	// per_channel: O(N) total traversal by fixing coords[axis] = ch and advancing only other axes.
	if shp.rank() <= 0 || cfg.scheme.axis < 0 || cfg.scheme.axis >= shp.rank() {
		return errors.new_literal(err_invalid_shape, .invalid_input, 'per_channel axis out of tensor rank')
	}
	ch_dim := shp.dim(cfg.scheme.axis) or { return translate_lower_error(err) }
	ch_count_u := check_scratch_cap(u64(ch_dim), u64(sizeof(Scale)))!
	ch_len_u := check_scratch_cap(n / u64(ch_dim), u64(sizeof(f64)))!
	ch_count := int(ch_count_u)
	ch_len := int(ch_len_u)
	mut scales := []Scale{len: ch_count}
	defer {
		unsafe { scales.free() }
	}
	mut ch_samples := []f64{len: ch_len}
	defer {
		unsafe { ch_samples.free() }
	}
	mut coords := []i64{len: shp.rank()}
	defer {
		unsafe { coords.free() }
	}
	for ch in 0 .. ch_count {
		for i in 0 .. coords.len {
			coords[i] = 0
		}
		coords[cfg.scheme.axis] = i64(ch)
		mut ci := 0
		for {
			ch_samples[ci] = view_at_coords_f64(v, coords)!
			ci++
			if !c_order_advance_except_axis(shp, cfg.scheme.axis, mut coords) {
				break
			}
		}
		scales[ch] = fit_scale_from_f64(ch_samples, cfg)!
	}
	mut params := per_channel_params(cfg.scheme.axis, scales)!
	mut ok := false
	defer {
		if !ok {
			params.destroy()
		}
	}
	// Measure overall report across all elements using fitted per-channel scales
	for i in 0 .. coords.len {
		coords[i] = 0
	}
	first_val := view_at_coords_f64(v, coords)!
	mut min_v := first_val
	mut max_v := first_val
	mut max_abs_error := 0.0
	mut clipped := u64(0)
	mut mse_acc := numeric.new_accumulator(.reject) or { return translate_lower_error(err) }
	mut sig_acc := numeric.new_accumulator(.reject) or { return translate_lower_error(err) }
	for {
		x := view_at_coords_f64(v, coords)!
		if x < min_v {
			min_v = x
		}
		if x > max_v {
			max_v = x
		}
		sc := params.scale_at(int(coords[cfg.scheme.axis]))!
		qmin_f := f64(sc.qmin())
		qmax_f := f64(sc.qmax())
		scaled := x / sc.value()
		if !math.is_finite(scaled) {
			clipped++
		} else {
			rounded := round_f64_by_policy(scaled, cfg.scheme.rounding)
			shifted := rounded + f64(sc.zero_point())
			if shifted < qmin_f || shifted > qmax_f {
				clipped++
			}
		}
		q := sc.quantize_scalar(x, cfg.scheme.rounding, .reject)!
		dq := sc.dequantize_scalar(q)!
		err_abs := math.abs(dq - x)
		if err_abs > max_abs_error {
			max_abs_error = err_abs
		}
		mse_acc.add(err_abs * err_abs) or { return translate_lower_error(err) }
		sig_acc.add(x * x) or { return translate_lower_error(err) }
		if !c_order_advance_i64(shp, mut coords) {
			break
		}
	}
	mse_sum := mse_acc.sum() or { return translate_lower_error(err) }
	sig_sum := sig_acc.sum() or { return translate_lower_error(err) }
	n_f := f64(n)
	mse := mse_sum / n_f
	rmse := math.sqrt(mse)
	sqnr_db := if mse_sum == 0.0 {
		if sig_sum > 0.0 {
			math.inf(1)
		} else {
			0.0
		}
	} else {
		10.0 * math.log10(sig_sum / mse_sum)
	}
	ok = true
	return params, CalibrationReport{
		sample_count:  n
		clipped_count: clipped
		min_val:       min_v
		max_val:       max_v
		max_abs_error: max_abs_error
		mse:           mse
		rmse:          rmse
		sqnr_db:       sqnr_db
	}
}
