module main

import base.errors
import tensor
import tensor.quantized

fn run_example() ! {
	samples := [-2.0, -0.5, 0.0, 1.5, 4.0]
	defer {
		unsafe { samples.free() }
	}
	sch := quantized.symmetric_i8_scheme(.nearest_even, .reject)!
	sc, rep := quantized.calibrate_f64(samples, quantized.CalibrationConfig{
		method:     .histogram_mse
		scheme:     sch
		min_scale:  0.001
		grid_steps: 16
		num_bins:   32
	})!
	mut params := quantized.per_tensor_params(sc)!
	defer {
		params.destroy()
	}
	mut t := tensor.from_slice[f64](samples, tensor.shape_1d(5)!, .row_major)!
	defer {
		t.destroy()
	}
	mut qt := quantized.quantize_f64(t.as_view()!, &params, sch)!
	defer {
		qt.destroy()
	}
	dot_res := quantized.dot_quantized(&qt, &qt, .checked_i32)!
	i8_raw := [i8(-128), 64, -32, 16]
	defer {
		unsafe { i8_raw.free() }
	}
	mut ti8 := tensor.from_slice[i8](i8_raw, tensor.shape_1d(4)!, .row_major)!
	defer {
		ti8.destroy()
	}
	i8_dot := quantized.dot_i8_view(ti8.as_view()!, ti8.as_view()!, .checked_i64)!

	w_data := [1.0, -2.0, 0.5, 0.0, 4.0, -1.0]
	x_data := [1.0, 0.5, -1.0]
	defer {
		unsafe {
			w_data.free()
			x_data.free()
		}
	}
	mut tw := tensor.from_slice[f64](w_data, tensor.shape_2d(2, 3)!, .row_major)!
	mut tx := tensor.from_slice[f64](x_data, tensor.shape_1d(3)!, .row_major)!
	mut tout := tensor.zeros[f64](tensor.shape_1d(2)!, .row_major)!
	defer {
		tw.destroy()
		tx.destroy()
		tout.destroy()
	}
	mut pw8 := quantized.pack_f64(tw.as_view()!, quantized.PackConfig{
		format:     .q8_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw8.destroy()
	}
	mut wire := pw8.encode_bytes()!
	defer {
		wire.destroy()
	}
	mut pw4 := quantized.pack_f64(tw.as_view()!, quantized.PackConfig{
		format:     .q4_0_v1
		block_size: 2
		rounding:   .nearest_even
		nan_policy: .reject
		min_scale:  0.001
	})!
	defer {
		pw4.destroy()
	}
	mut omv := tout.as_mut_view()!
	quantized.gemv_packed_into_f64(mut omv, &pw8, tx.as_view()!, .reject)!
	gemv0 := tout.at_1d(0)!
	w_len := wire.len()
	q4_b := pw4.block_count()
	unsafe {
		C.printf(c'tensor 0.2.0 quantized pack v%u: rmse=%.6f dot=%.6f i8_dot=%lld gemv0=%.6f wire=%d q4_blocks=%llu\n',
			u32(quantized.pack_format_version), rep.rmse, dot_res.value, i8_dot.raw_accum,
			gemv0, w_len, q4_b)
	}
}

fn main() {
	run_example() or {
		errors.destroy_error(err)
		eprintln('quantized example failed')
		exit(1)
	}
}
