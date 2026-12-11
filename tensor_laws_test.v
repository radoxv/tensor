module tensor

import base.errors
import kernels.random

fn test_law_broadcast_commutativity_identity_associativity() {
	mut rng := random.seeded(random.seed_from_u64(0x9e3779b97f4a7c15), .pcg32_v1)!
	sc := scalar_shape()
	for _ in 0 .. 24 {
		r1 := int(rng.next_u64_bounded(4)!)
		r2 := int(rng.next_u64_bounded(4)!)
		r3 := int(rng.next_u64_bounded(4)!)
		mut d1 := []i64{cap: 4}
		mut d2 := []i64{cap: 4}
		mut d3 := []i64{cap: 4}
		for _ in 0 .. r1 {
			d1 << rng.range_i64(1, 5)!
		}
		for _ in 0 .. r2 {
			d2 << rng.range_i64(1, 5)!
		}
		for _ in 0 .. r3 {
			d3 << rng.range_i64(1, 5)!
		}
		s1 := new_shape_i64(d1)!
		s2 := new_shape_i64(d2)!
		s3 := new_shape_i64(d3)!
		unsafe {
			d1.free()
			d2.free()
			d3.free()
		}
		// Identity
		assert s1.broadcast(sc)!.equals(s1)
		assert sc.broadcast(s1)!.equals(s1)

		// Commutativity
		mut ok12 := true
		ab := s1.broadcast(s2) or {
			errors.destroy_error(err)
			ok12 = false
			Shape{}
		}
		mut ok21 := true
		ba := s2.broadcast(s1) or {
			errors.destroy_error(err)
			ok21 = false
			Shape{}
		}
		assert ok12 == ok21
		if ok12 {
			assert ab.equals(ba)
		}

		// Associativity when all pairwise valid
		if ok12 {
			bc := s2.broadcast(s3) or {
				errors.destroy_error(err)
				continue
			}
			abc1 := ab.broadcast(s3) or {
				errors.destroy_error(err)
				continue
			}
			abc2 := s1.broadcast(bc) or {
				errors.destroy_error(err)
				continue
			}
			assert abc1.equals(abc2)
		}
	}
}

fn test_law_flip_and_transpose_involutions() {
	vals := [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0]
	defer {
		unsafe { vals.free() }
	}
	mut t := from_slice[f64](vals, shape_3d(2, 2, 3)!, .row_major)!
	defer {
		t.destroy()
	}
	v := t.as_view()!
	for ax in 0 .. 3 {
		fl1 := v.flip_axis(ax)!
		fl2 := fl1.flip_axis(ax)!
		assert fl2.layout().equals(v.layout())
	}
	perm := [2, 0, 1]
	inv_perm := [1, 2, 0]
	defer {
		unsafe {
			perm.free()
			inv_perm.free()
		}
	}
	tr := v.transpose(perm)!
	tr_back := tr.transpose(inv_perm)!
	assert tr_back.layout().equals(v.layout())
}

fn test_law_reshape_refinement() {
	mut vals := []f64{cap: 24}
	defer {
		unsafe { vals.free() }
	}
	for i in 0 .. 24 {
		vals << f64(i + 1)
	}
	mut t := from_slice[f64](vals, shape_3d(2, 3, 4)!, .row_major)!
	defer {
		t.destroy()
	}
	v := t.as_view()!
	target := shape_2d(4, 6)!
	rv := v.reshape_view(target)!
	for f in 0 .. 24 {
		i0 := f / 12
		i1 := (f % 12) / 4
		i2 := f % 4
		r0 := f / 6
		r1 := f % 6
		assert rv.at_2d(r0, r1)! == v.at_3d(i0, i1, i2)!
	}
}

fn check_strided_bounds_loop(v TensorView[f64]) ! {
	mut rng := random.seeded(random.seed_from_u64(0x123456789abcdef0), .xoshiro256ss_v1)!
	for _ in 0 .. 16 {
		f0 := if rng.next_bool()! { v.flip_axis(0)! } else { v }
		f2 := if rng.next_bool()! { f0.flip_axis(2)! } else { f0 }
		cur := f2.slice_axis(2, 0, 4, 2)!
		l := cur.layout()
		min_off := l.min_offset()!
		max_off := l.max_offset()!
		assert min_off >= 0 && max_off < l.buffer_len()
		d0 := int(cur.shape().dim(0)!)
		d1 := int(cur.shape().dim(1)!)
		d2 := int(cur.shape().dim(2)!)
		for i in 0 .. d0 {
			for j in 0 .. d1 {
				for k in 0 .. d2 {
					off := l.offset_of_3d(i, j, k)!
					assert off >= min_off && off <= max_off
				}
			}
		}
	}
}

fn test_law_strided_bounds() {
	mut vals := []f64{cap: 24}
	defer {
		unsafe { vals.free() }
	}
	for i in 0 .. 24 {
		vals << f64(i + 1)
	}
	mut t := from_slice[f64](vals, shape_3d(2, 3, 4)!, .row_major)!
	defer {
		t.destroy()
	}
	v := t.as_view()!
	check_strided_bounds_loop(v)!
}
