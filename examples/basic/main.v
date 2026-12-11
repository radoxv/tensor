module main

import base.errors
import kernels
import tensor

fn run_basic() ! {
	a_vals := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
	b_vals := [10.0, 20.0]
	defer {
		unsafe {
			a_vals.free()
			b_vals.free()
		}
	}
	mut a := tensor.from_slice[f64](a_vals, tensor.shape_2d(2, 3)!, .row_major)!
	mut b := tensor.from_slice[f64](b_vals, tensor.shape_2d(2, 1)!, .row_major)!
	mut prod := tensor.zeros[f64](tensor.shape_2d(2, 2)!, .row_major)!
	mut sum_out := tensor.zeros[f64](tensor.shape_2d(2, 3)!, .row_major)!
	defer {
		a.destroy()
		b.destroy()
		prod.destroy()
		sum_out.destroy()
	}

	av := a.as_view()!
	atr := av.transpose_2d()!
	aflip := av.flip_axis(1)!
	mut pmv := prod.as_mut_view()!
	tensor.matmul_into_f64(mut pmv, av, atr, .strict, .reject)!

	mut smv := sum_out.as_mut_view()!
	tensor.add_into_f64(mut smv, aflip, b.as_view()!, .forbid_overlap, .reject)!

	mut cap := tensor.export_dlpack_borrowed[f64](prod.as_view()!)!
	defer {
		cap.destroy()
	}
	mut copied := tensor.consume_dlpack_copy[f64](mut cap, .row_major)!
	defer {
		copied.destroy()
	}
	total := tensor.sum_f64(copied.as_view()!, .strict, .reject)!
	b00 := sum_out.at_2d(0, 0)!
	unsafe {
		C.printf(c'tensor 0.1.0 matmul_sum=%.1f bcast_00=%.1f\n', total, b00)
	}
}

fn main() {
	run_basic() or {
		errors.destroy_error(err)
		eprintln('basic example failed')
		exit(1)
	}
	_ = kernels.version
}
