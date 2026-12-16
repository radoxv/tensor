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
	histogram_mse
	histogram_kl
}

// Explicit bounded histogram bin limits for .histogram_mse and .histogram_kl calibration.
pub const hist_mse_min_bins = 16
pub const hist_kl_min_bins = 256
pub const hist_max_bins = 4096

// CalibrationConfig declares all calibration parameters explicitly with zero hidden defaults.
// min_scale must be strictly positive and finite (with finite 1.0 / min_scale) as the all-zero range floor.
// num_bins is required for .histogram_mse ([16, 4096]) and .histogram_kl ([256, 4096]).
pub struct CalibrationConfig {
pub:
	method        CalibrationMethod
	scheme        QuantScheme
	min_scale     f64
	percentile_lo f64
	percentile_hi f64
	grid_steps    int
	num_bins      int
}

// validate verifies method, scheme (requiring nan_policy == .reject), positive finite min_scale,
// percentile bounds [0, 100] with lo < hi, grid_steps in [2, 1024], and explicit num_bins for
// histogram calibration methods.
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
	if c.method == .mse_grid || c.method == .histogram_mse || c.method == .histogram_kl {
		if c.grid_steps < 2 || c.grid_steps > 1024 {
			return errors.new_literal(err_invalid_calibration, .invalid_input, 'grid_steps must be in [2, 1024]')
		}
	}
	if c.method == .histogram_mse {
		if c.num_bins < hist_mse_min_bins || c.num_bins > hist_max_bins {
			return errors.new_literal(err_invalid_calibration, .invalid_input, 'num_bins must be in [16, 4096] for histogram_mse')
		}
	}
	if c.method == .histogram_kl {
		if c.num_bins < hist_kl_min_bins || c.num_bins > hist_max_bins {
			return errors.new_literal(err_invalid_calibration, .invalid_input, 'num_bins must be in [256, 4096] for histogram_kl')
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

@[inline]
fn hist_clamp_bin(b_f f64, num_bins int) int {
	if math.is_nan(b_f) || math.is_inf(b_f, 0) || b_f <= 0.0 {
		return 0
	}
	max_f := f64(num_bins)
	if b_f >= max_f {
		return num_bins - 1
	}
	if !math.is_nan(b_f) && !math.is_inf(b_f, 0) && b_f >= 0.0 && b_f < max_f {
		return int(b_f)
	}
	return 0
}

fn measure_histogram_mse_sum(active_cnt []f64, active_mean []f64, sc Scale, rounding QuantRounding, norm_exp int) !f64 {
	mut mse_acc := numeric.new_accumulator(.reject) or { return translate_lower_error(err) }
	for j in 0 .. active_cnt.len {
		mu := active_mean[j]
		q := sc.quantize_scalar(mu, rounding, .reject)!
		dq := sc.dequantize_scalar(q)!
		// Exact power-of-two normalization preserves residual ordering with zero rounding error,
		// preventing f64 underflow on tiny scales (e.g. 2^-600) and overflow on huge scales.
		scaled_diff := math.ldexp(dq - mu, -norm_exp)
		sq := scaled_diff * scaled_diff
		term := active_cnt[j] * sq
		if !math.is_finite(sq) || !math.is_finite(term) {
			return math.inf(1)
		}
		mse_acc.add(term) or {
			errors.destroy_error(err)
			return math.inf(1)
		}
	}
	total := mse_acc.sum() or {
		errors.destroy_error(err)
		return math.inf(1)
	}
	if !math.is_finite(total) {
		return math.inf(1)
	}
	return total
}

fn fit_histogram_mse(samples []f64, min_v f64, max_v f64, absmax f64, cfg CalibrationConfig) !Scale {
	if absmax == 0.0 || min_v == max_v {
		return fit_range_to_scale(min_v, max_v, absmax, cfg)
	}
	num_bins := cfg.num_bins
	use_welford := !math.is_finite(f64(samples.len) * absmax)
	if cfg.scheme.symmetry == .symmetric {
		mut cnt := []u64{len: num_bins}
		mut acc_val := []f64{len: num_bins}
		mut bin_min := []f64{len: num_bins}
		mut bin_max := []f64{len: num_bins}
		defer {
			unsafe {
				cnt.free()
				acc_val.free()
				bin_min.free()
				bin_max.free()
			}
		}
		inv_w := f64(num_bins) / absmax
		inv_ok := math.is_finite(inv_w)
		for x in samples {
			ax := math.abs(x)
			b_f := if inv_ok { ax * inv_w } else { (ax / absmax) * f64(num_bins) }
			b := hist_clamp_bin(b_f, num_bins)
			if cnt[b] == 0 {
				bin_min[b] = ax
				bin_max[b] = ax
			} else {
				if ax < bin_min[b] {
					bin_min[b] = ax
				}
				if ax > bin_max[b] {
					bin_max[b] = ax
				}
			}
			cnt[b]++
			if use_welford {
				acc_val[b] += (ax - acc_val[b]) / f64(cnt[b])
			} else {
				acc_val[b] += ax
			}
		}
		mut active_cnt := []f64{cap: num_bins}
		mut active_mean := []f64{cap: num_bins}
		defer {
			unsafe {
				active_cnt.free()
				active_mean.free()
			}
		}
		for b in 0 .. num_bins {
			if cnt[b] > 0 {
				cf := f64(cnt[b])
				mut mu := if use_welford { acc_val[b] } else { acc_val[b] / cf }
				if mu < bin_min[b] {
					mu = bin_min[b]
				} else if mu > bin_max[b] {
					mu = bin_max[b]
				}
				active_cnt << cf
				active_mean << mu
			}
		}
		m := active_cnt.len
		n_q := if m < cfg.grid_steps { m } else { cfg.grid_steps }
		mut cands := []f64{cap: cfg.grid_steps + n_q}
		defer {
			unsafe { cands.free() }
		}
		for k in 0 .. cfg.grid_steps {
			cands << absmax * (f64(k + 1) / f64(cfg.grid_steps))
		}
		for k in 0 .. n_q {
			pos := if n_q <= 1 { m - 1 } else { int(i64(k) * i64(m - 1) / i64(n_q - 1)) }
			if active_mean[pos] > 0.0 && active_mean[pos] <= absmax {
				cands << active_mean[pos]
			}
		}
		heapsort_f64_inplace(mut cands)
		_, norm_exp := math.frexp(absmax)
		mut best_scale := Scale{}
		mut best_mse := 0.0
		mut has_best := false
		mut prev_t := -1.0
		for t_val in cands {
			if t_val <= prev_t {
				continue
			}
			prev_t = t_val
			cand := fit_range_to_scale(-t_val, t_val, t_val, cfg)!
			cand_mse := measure_histogram_mse_sum(active_cnt, active_mean, cand,
				cfg.scheme.rounding, norm_exp)!
			if !math.is_finite(cand_mse) {
				continue
			}
			// Ascending order + <= tie-break: larger threshold (less clipping) wins ties.
			if !has_best || cand_mse <= best_mse {
				has_best = true
				best_mse = cand_mse
				best_scale = cand
			}
		}
		if !has_best {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite histogram mse for all candidates')
		}
		return best_scale
	}
	// Affine: zero-preserving range [min(min_v, 0), max(max_v, 0)]
	lo := if min_v < 0.0 { min_v } else { 0.0 }
	hi := if max_v > 0.0 { max_v } else { 0.0 }
	if hi == lo {
		return fit_range_to_scale(min_v, max_v, absmax, cfg)
	}
	mut cnt := []u64{len: num_bins}
	mut acc_val := []f64{len: num_bins}
	mut bin_min := []f64{len: num_bins}
	mut bin_max := []f64{len: num_bins}
	defer {
		unsafe {
			cnt.free()
			acc_val.free()
			bin_min.free()
			bin_max.free()
		}
	}
	span := hi - lo
	half_mode := !math.is_finite(span)
	half_lo := lo * 0.5
	half_span := hi * 0.5 - half_lo
	inv_w := if half_mode { 0.0 } else { f64(num_bins) / span }
	inv_ok := !half_mode && math.is_finite(inv_w)
	for x in samples {
		b_f := if half_mode {
			((x * 0.5 - half_lo) / half_span) * f64(num_bins)
		} else if inv_ok {
			(x - lo) * inv_w
		} else {
			((x - lo) / span) * f64(num_bins)
		}
		b := hist_clamp_bin(b_f, num_bins)
		if cnt[b] == 0 {
			bin_min[b] = x
			bin_max[b] = x
		} else {
			if x < bin_min[b] {
				bin_min[b] = x
			}
			if x > bin_max[b] {
				bin_max[b] = x
			}
		}
		cnt[b]++
		if use_welford {
			acc_val[b] += (x - acc_val[b]) / f64(cnt[b])
		} else {
			acc_val[b] += x
		}
	}
	mut active_cnt := []f64{cap: num_bins}
	mut active_mean := []f64{cap: num_bins}
	defer {
		unsafe {
			active_cnt.free()
			active_mean.free()
		}
	}
	for b in 0 .. num_bins {
		if cnt[b] > 0 {
			cf := f64(cnt[b])
			mut mu := if use_welford { acc_val[b] } else { acc_val[b] / cf }
			if mu < bin_min[b] {
				mu = bin_min[b]
			} else if mu > bin_max[b] {
				mu = bin_max[b]
			}
			active_cnt << cf
			active_mean << mu
		}
	}
	m := active_cnt.len
	n_q := if m < cfg.grid_steps { m } else { cfg.grid_steps }
	mut factors := []f64{cap: cfg.grid_steps + n_q}
	defer {
		unsafe { factors.free() }
	}
	for k in 0 .. cfg.grid_steps {
		factors << f64(k + 1) / f64(cfg.grid_steps)
	}
	max_end := math.max(math.abs(lo), math.abs(hi))
	for k in 0 .. n_q {
		pos := if n_q <= 1 { m - 1 } else { int(i64(k) * i64(m - 1) / i64(n_q - 1)) }
		f := math.abs(active_mean[pos]) / max_end
		if math.is_finite(f) && f > 0.0 && f <= 1.0 {
			factors << f
		}
	}
	heapsort_f64_inplace(mut factors)
	_, norm_exp := math.frexp(max_end)
	mut best_scale := Scale{}
	mut best_mse := 0.0
	mut has_best := false
	mut prev_f := -1.0
	for factor in factors {
		if factor <= prev_f {
			continue
		}
		prev_f = factor
		c_lo := lo * factor
		c_hi := hi * factor
		cand := fit_range_to_scale(c_lo, c_hi, math.max(math.abs(c_lo), math.abs(c_hi)), cfg)!
		cand_mse := measure_histogram_mse_sum(active_cnt, active_mean, cand,
			cfg.scheme.rounding, norm_exp)!
		if !math.is_finite(cand_mse) {
			continue
		}
		if !has_best || cand_mse <= best_mse {
			has_best = true
			best_mse = cand_mse
			best_scale = cand
		}
	}
	if !has_best {
		return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite histogram mse for all candidates')
	}
	return best_scale
}

fn kl_divergence_window(hist []f64, s_lo int, s_hi int, q_bins int, left_tail f64, right_tail f64, total f64, mut q_expanded []f64) (f64, bool) {
	t := s_hi - s_lo
	if t <= 0 {
		return 0.0, false
	}
	for i in 0 .. t {
		q_expanded[i] = 0.0
	}
	stride := f64(t) / f64(q_bins)
	for cb in 0 .. q_bins {
		left := f64(cb) * stride
		right := f64(cb + 1) * stride
		l_i := hist_clamp_bin(math.floor(left), t)
		mut r_i := t
		ceil_r := math.ceil(right)
		if !math.is_nan(ceil_r) && !math.is_inf(ceil_r, 0) && ceil_r >= 0.0 && ceil_r < f64(t) {
			r_i = int(ceil_r)
		}
		mut bin_mass := 0.0
		mut norm_weight := 0.0
		for j := l_i; j < r_i; j++ {
			hj := hist[s_lo + j]
			active := hj > 0.0 || (j == 0 && left_tail > 0.0) || (j == t - 1 && right_tail > 0.0)
			if !active {
				continue
			}
			ov_lo := if f64(j) > left { f64(j) } else { left }
			ov_hi := if f64(j + 1) < right { f64(j + 1) } else { right }
			w := ov_hi - ov_lo
			if w > 0.0 {
				bin_mass += hj * w
				norm_weight += w
			}
		}
		if bin_mass > 0.0 && norm_weight > 0.0 {
			density := bin_mass / norm_weight
			for j := l_i; j < r_i; j++ {
				hj := hist[s_lo + j]
				active := hj > 0.0 || (j == 0 && left_tail > 0.0)
					|| (j == t - 1 && right_tail > 0.0)
				if !active {
					continue
				}
				ov_lo := if f64(j) > left { f64(j) } else { left }
				ov_hi := if f64(j + 1) < right { f64(j + 1) } else { right }
				w := ov_hi - ov_lo
				if w > 0.0 {
					q_expanded[j] += density * w
				}
			}
		}
	}
	mut q_tot := 0.0
	for i in 0 .. t {
		q_tot += q_expanded[i]
	}
	if q_tot <= 0.0 {
		return 0.0, false
	}
	if (left_tail > 0.0 && q_expanded[0] <= 0.0) || (right_tail > 0.0 && q_expanded[t - 1] <= 0.0) {
		return 0.0, false
	}
	mut kl := 0.0
	for i in 0 .. t {
		mut p_raw := hist[s_lo + i]
		if i == 0 {
			p_raw += left_tail
		}
		if i == t - 1 {
			p_raw += right_tail
		}
		if p_raw > 0.0 {
			qn := q_expanded[i] / q_tot
			if qn <= 0.0 {
				return 0.0, false
			}
			pn := p_raw / total
			kl += pn * math.log(pn / qn)
		}
	}
	if !math.is_finite(kl) {
		return 0.0, false
	}
	return kl, true
}

fn fit_histogram_kl_onesided(hist []f64, total f64, q_bins int, grid_steps int) int {
	num_bins := hist.len
	mut pref := []f64{len: num_bins + 1}
	mut q_expanded := []f64{len: num_bins}
	defer {
		unsafe {
			pref.free()
			q_expanded.free()
		}
	}
	for i in 0 .. num_bins {
		pref[i + 1] = pref[i] + hist[i]
	}
	span_t := num_bins - q_bins
	n_cands := if span_t + 1 <= grid_steps { span_t + 1 } else { grid_steps }
	mut best_t := num_bins
	mut best_kl := 0.0
	mut has_best := false
	mut prev_t := -1
	for k in 0 .. n_cands {
		t := if n_cands <= 1 {
			num_bins
		} else {
			q_bins + int(i64(k) * i64(span_t) / i64(n_cands - 1))
		}
		if t <= prev_t {
			continue
		}
		prev_t = t
		tail := total - pref[t]
		kl, valid := kl_divergence_window(hist, 0, t, q_bins, 0.0, tail, total, mut q_expanded)
		if valid && (!has_best || kl <= best_kl) {
			has_best = true
			best_kl = kl
			best_t = t
		}
	}
	return best_t
}

fn fit_histogram_kl(samples []f64, min_v f64, max_v f64, absmax f64, cfg CalibrationConfig) !Scale {
	if absmax == 0.0 || min_v == max_v {
		return fit_range_to_scale(min_v, max_v, absmax, cfg)
	}
	num_bins := cfg.num_bins
	total := f64(samples.len)
	mut hist := []f64{len: num_bins}
	defer {
		unsafe { hist.free() }
	}
	if cfg.scheme.symmetry == .symmetric {
		inv_w := f64(num_bins) / absmax
		inv_ok := math.is_finite(inv_w)
		for x in samples {
			ax := math.abs(x)
			b_f := if inv_ok { ax * inv_w } else { (ax / absmax) * f64(num_bins) }
			b := hist_clamp_bin(b_f, num_bins)
			hist[b] += 1.0
		}
		best_t := fit_histogram_kl_onesided(hist, total, 128, cfg.grid_steps)
		thresh := if best_t == num_bins {
			absmax
		} else {
			(f64(best_t) - 0.5) * (absmax / f64(num_bins))
		}
		return fit_range_to_scale(-thresh, thresh, thresh, cfg)
	}
	lo := if min_v < 0.0 { min_v } else { 0.0 }
	hi := if max_v > 0.0 { max_v } else { 0.0 }
	if hi == lo {
		return fit_range_to_scale(min_v, max_v, absmax, cfg)
	}
	q_bins := 256
	if lo == 0.0 {
		inv_w := f64(num_bins) / hi
		inv_ok := math.is_finite(inv_w)
		for x in samples {
			b_f := if inv_ok { x * inv_w } else { (x / hi) * f64(num_bins) }
			b := hist_clamp_bin(b_f, num_bins)
			hist[b] += 1.0
		}
		best_t := fit_histogram_kl_onesided(hist, total, q_bins, cfg.grid_steps)
		c_hi := if best_t == num_bins {
			hi
		} else {
			(f64(best_t) - 0.5) * (hi / f64(num_bins))
		}
		return fit_range_to_scale(0.0, c_hi, c_hi, cfg)
	}
	if hi == 0.0 {
		neg_lo := -lo
		inv_w := f64(num_bins) / neg_lo
		inv_ok := math.is_finite(inv_w)
		for x in samples {
			nx := -x
			b_f := if inv_ok { nx * inv_w } else { (nx / neg_lo) * f64(num_bins) }
			b := hist_clamp_bin(b_f, num_bins)
			hist[b] += 1.0
		}
		best_t := fit_histogram_kl_onesided(hist, total, q_bins, cfg.grid_steps)
		c_mag := if best_t == num_bins {
			neg_lo
		} else {
			(f64(best_t) - 0.5) * (neg_lo / f64(num_bins))
		}
		return fit_range_to_scale(-c_mag, 0.0, c_mag, cfg)
	}
	// Two-sided signed affine [lo, hi] with lo < 0 < hi
	span := hi - lo
	half_mode := !math.is_finite(span)
	half_lo := lo * 0.5
	half_span := hi * 0.5 - half_lo
	inv_w := if half_mode { 0.0 } else { f64(num_bins) / span }
	inv_ok := !half_mode && math.is_finite(inv_w)
	for x in samples {
		b_f := if half_mode {
			((x * 0.5 - half_lo) / half_span) * f64(num_bins)
		} else if inv_ok {
			(x - lo) * inv_w
		} else {
			((x - lo) / span) * f64(num_bins)
		}
		b := hist_clamp_bin(b_f, num_bins)
		hist[b] += 1.0
	}
	mut pref := []f64{len: num_bins + 1}
	mut q_expanded := []f64{len: num_bins}
	defer {
		unsafe {
			pref.free()
			q_expanded.free()
		}
	}
	for i in 0 .. num_bins {
		pref[i + 1] = pref[i] + hist[i]
	}
	z_pos := if half_mode { (-half_lo) / half_span } else { (-lo) / span }
	span_t := num_bins - q_bins
	n_cands := if span_t + 1 <= cfg.grid_steps { span_t + 1 } else { cfg.grid_steps }
	mut best_t := num_bins
	mut best_s_lo := 0
	mut best_kl := 0.0
	mut has_best := false
	mut prev_t := -1
	for k in 0 .. n_cands {
		t := if n_cands <= 1 {
			num_bins
		} else {
			q_bins + int(i64(k) * i64(span_t) / i64(n_cands - 1))
		}
		if t <= prev_t {
			continue
		}
		prev_t = t
		dropped := num_bins - t
		mut s_lo := hist_clamp_bin(math.floor(z_pos * f64(dropped)), dropped + 1)
		if s_lo + t > num_bins {
			s_lo = num_bins - t
		}
		s_hi := s_lo + t
		left_tail := pref[s_lo]
		right_tail := total - pref[s_hi]
		kl, valid := kl_divergence_window(hist, s_lo, s_hi, q_bins, left_tail, right_tail,
			total, mut q_expanded)
		if valid && (!has_best || kl <= best_kl) {
			has_best = true
			best_kl = kl
			best_t = t
			best_s_lo = s_lo
		}
	}
	if best_t == num_bins {
		return fit_range_to_scale(lo, hi, absmax, cfg)
	}
	best_s_hi := best_s_lo + best_t
	mut c_lo := if half_mode {
		(half_lo + (f64(best_s_lo) + 0.5) * (half_span / f64(num_bins))) * 2.0
	} else {
		lo + (f64(best_s_lo) + 0.5) * (span / f64(num_bins))
	}
	mut c_hi := if half_mode {
		(half_lo + (f64(best_s_hi) - 0.5) * (half_span / f64(num_bins))) * 2.0
	} else {
		lo + (f64(best_s_hi) - 0.5) * (span / f64(num_bins))
	}
	if c_lo > 0.0 {
		c_lo = 0.0
	}
	if c_hi < 0.0 {
		c_hi = 0.0
	}
	return fit_range_to_scale(c_lo, c_hi, math.max(math.abs(c_lo), math.abs(c_hi)), cfg)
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
		.histogram_mse {
			return fit_histogram_mse(samples, min_v, max_v, absmax, cfg)
		}
		.histogram_kl {
			return fit_histogram_kl(samples, min_v, max_v, absmax, cfg)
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
	// Measure overall report across all elements using fitted per-channel scales before constructing QuantParams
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
		sc := scales[int(coords[cfg.scheme.axis])]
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
	params := per_channel_params(cfg.scheme.axis, scales)!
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
