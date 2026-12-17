module quantized

import base.errors
import kernels
import kernels.bits
import math
import math.bits as mbits
import memory
import tensor

// Wire magic ('TXQW') and schema version for versioned blockwise PackedWeights serialization.
pub const pack_magic = [u8(`T`), `X`, `Q`, `W`]!
pub const pack_format_version = u16(1)
pub const min_block_size = u32(2)
pub const max_block_size = u32(4096)

// PackFormat identifies the blockwise quantized storage format. Zero value .unset fails closed.
pub enum PackFormat {
	unset
	q8_0_v1
	q4_0_v1
}

// PackConfig declares blockwise packing policies explicitly with zero hidden defaults.
// Requires nan_policy == .reject, block_size in [2, 4096] (even for q4_0_v1), and positive
// finite min_scale that remains positive and finite with finite reciprocal after narrowing to f32.
pub struct PackConfig {
pub:
	format     PackFormat
	block_size u32
	rounding   QuantRounding
	nan_policy kernels.NanPolicy
	min_scale  f64
}

fn validate_f32_scale(s32 f32) ! {
	s64 := f64(s32)
	if !math.is_finite(s64) || s32 <= 0.0 {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'f32 scale must be positive and finite')
	}
	inv32 := f32(1.0) / s32
	if !math.is_finite(f64(inv32)) || inv32 <= 0.0 {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'f32 scale reciprocal must be finite in f32')
	}
}

fn check_scratch_cap(count u64, elem_size u64) !u64 {
	if count > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'scratch element count exceeds max_int')
	}
	byte_len := memory.checked_mul_u64(count, elem_size) or { return translate_lower_error(err) }
	if byte_len > u64(max_int) - u64(64) || !memory.check_array_metadata_cap(int(count), elem_size) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'scratch byte footprint exceeds max_int')
	}
	return count
}

// validate checks all PackConfig policies and f32-representable min_scale bounds.
pub fn (c PackConfig) validate() ! {
	if c.format == .unset || c.rounding == .unset || c.nan_policy == .unset {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'unset pack policy')
	}
	if c.nan_policy != .reject {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'pack nan_policy must be .reject')
	}
	if c.block_size < min_block_size || c.block_size > max_block_size {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'block_size out of [2, 4096]')
	}
	if c.format == .q4_0_v1 && (c.block_size % 2) != 0 {
		return errors.new_literal(err_invalid_policy, .invalid_input, 'q4_0_v1 requires even block_size')
	}
	if !math.is_finite(c.min_scale) || c.min_scale <= 0.0 {
		return errors.new_literal(err_invalid_scale, .invalid_input, 'min_scale must be positive and finite')
	}
	validate_f32_scale(f32(c.min_scale))!
}

fn pack_block_byte_size(fmt PackFormat, blk_size u32) u64 {
	return match fmt {
		.q8_0_v1 { u64(4) + u64(blk_size) }
		.q4_0_v1 { u64(4) + u64(blk_size / 2) }
		.unset { u64(0) }
	}
}

fn pack_block_count(numel u64, blk_size u32) u64 {
	if numel == 0 {
		return u64(0)
	}
	return u64(1) + (numel - u64(1)) / u64(blk_size)
}

fn pack_header_bytes(rank int) u64 {
	return u64(16) + u64(rank) * u64(8)
}

fn write_u16_le(mut dst []u8, off int, v u16) {
	dst[off] = u8(v & 0xff)
	dst[off + 1] = u8((v >> 8) & 0xff)
}

fn write_u32_le(mut dst []u8, off int, v u32) {
	dst[off] = u8(v & 0xff)
	dst[off + 1] = u8((v >> 8) & 0xff)
	dst[off + 2] = u8((v >> 16) & 0xff)
	dst[off + 3] = u8((v >> 24) & 0xff)
}

fn write_u64_le(mut dst []u8, off int, v u64) {
	dst[off] = u8(v & 0xff)
	dst[off + 1] = u8((v >> 8) & 0xff)
	dst[off + 2] = u8((v >> 16) & 0xff)
	dst[off + 3] = u8((v >> 24) & 0xff)
	dst[off + 4] = u8((v >> 32) & 0xff)
	dst[off + 5] = u8((v >> 40) & 0xff)
	dst[off + 6] = u8((v >> 48) & 0xff)
	dst[off + 7] = u8((v >> 56) & 0xff)
}

fn read_u16_le(src []u8, off int) u16 {
	return u16(src[off]) | (u16(src[off + 1]) << 8)
}

fn read_u32_le(src []u8, off int) u32 {
	return u32(src[off]) | (u32(src[off + 1]) << 8) | (u32(src[off + 2]) << 16) | (u32(src[off + 3]) << 24)
}

fn read_u64_le(src []u8, off int) u64 {
	return u64(src[off]) | (u64(src[off + 1]) << 8) | (u64(src[off + 2]) << 16) | (u64(src[off + 3]) << 24) | (u64(src[off + 4]) << 32) | (u64(src[off + 5]) << 40) | (u64(src[off + 6]) << 48) | (u64(src[off + 7]) << 56)
}

fn buf_read_u32_le(buf &memory.Buffer[u8], off int) !u32 {
	b0 := u32(buf.at(off) or { return translate_lower_error(err) })
	b1 := u32(buf.at(off + 1) or { return translate_lower_error(err) })
	b2 := u32(buf.at(off + 2) or { return translate_lower_error(err) })
	b3 := u32(buf.at(off + 3) or { return translate_lower_error(err) })
	return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
}

fn quantize_pack_q8(x f64, s64 f64, rounding QuantRounding) i8 {
	scaled := x / s64
	if !math.is_finite(scaled) {
		return if scaled > 0.0 { i8(127) } else { i8(-127) }
	}
	mut r := round_f64_by_policy(scaled, rounding)
	if r < -127.0 {
		r = -127.0
	} else if r > 127.0 {
		r = 127.0
	}
	if !math.is_nan(r) && !math.is_inf(r, 0) && r >= -127.0 && r <= 127.0 {
		return i8(r)
	}
	return i8(0)
}

fn quantize_pack_q4_nibble(x f64, s64 f64, rounding QuantRounding) u8 {
	scaled := x / s64
	mut r := if !math.is_finite(scaled) {
		if scaled > 0.0 { 7.0 } else { -7.0 }
	} else {
		round_f64_by_policy(scaled, rounding)
	}
	if r < -7.0 {
		r = -7.0
	} else if r > 7.0 {
		r = 7.0
	}
	if !math.is_nan(r) && !math.is_inf(r, 0) && r >= -7.0 && r <= 7.0 {
		return u8(i32(r) + 8)
	}
	return u8(8)
}

// PackedWeights owns versioned blockwise quantized weights backed by memory.Buffer[u8].
// Zero value PackedWeights{} is invalid (is_valid() == false). Call destroy() idempotently under -gc none.
pub struct PackedWeights {
mut:
	buf         memory.Buffer[u8]
	has_buf     bool
	fmt         PackFormat
	ver         u16
	blk_size    u32
	blk_count   u64
	shp         tensor.Shape
	payload_len u64
	checksum    u32
	valid       bool
}

fn pack_from_flat_f64_ptr(flat &f64, shp tensor.Shape, cfg PackConfig) !PackedWeights {
	numel := shp.numel()
	blk_count := pack_block_count(numel, cfg.block_size)
	blk_bytes := pack_block_byte_size(cfg.format, cfg.block_size)
	payload_len := memory.checked_mul_u64(blk_count, blk_bytes) or {
		return translate_lower_error(err)
	}
	hdr_len := pack_header_bytes(shp.rank())
	hdr_plus_pay := memory.checked_add_u64(hdr_len, payload_len) or {
		return translate_lower_error(err)
	}
	total_wire := memory.checked_add_u64(hdr_plus_pay, u64(4)) or {
		return translate_lower_error(err)
	}
	if total_wire > u64(max_int) - u64(64) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'encoded packed size exceeds max_int')
	}
	hdr_len_i := int(hdr_len)
	mut hdr := []u8{len: hdr_len_i}
	defer {
		unsafe { hdr.free() }
	}
	hdr[0] = pack_magic[0]
	hdr[1] = pack_magic[1]
	hdr[2] = pack_magic[2]
	hdr[3] = pack_magic[3]
	write_u16_le(mut hdr, 4, pack_format_version)
	write_u16_le(mut hdr, 6, u16(cfg.format))
	write_u32_le(mut hdr, 8, cfg.block_size)
	write_u32_le(mut hdr, 12, u32(shp.rank()))
	for i in 0 .. shp.rank() {
		d := shp.dim(i) or { return translate_lower_error(err) }
		write_u64_le(mut hdr, 16 + i * 8, u64(d))
	}
	mut crc := bits.crc32c_init()
	crc = bits.crc32c_update(crc, hdr)
	if payload_len == 0 {
		checksum := bits.crc32c_finalize(crc)
		return PackedWeights{
			has_buf:     false
			fmt:         cfg.format
			ver:         pack_format_version
			blk_size:    cfg.block_size
			blk_count:   0
			shp:         shp
			payload_len: 0
			checksum:    checksum
			valid:       true
		}
	}
	mut buf := memory.buffer[u8](int(payload_len)) or { return translate_lower_error(err) }
	b_addr := buf.address() or {
		buf.destroy()
		return translate_lower_error(err)
	}
	b_ptr := unsafe { &u8(voidptr(b_addr)) }
	mut blk_buf := []u8{len: int(blk_bytes)}
	bsize := int(cfg.block_size)
	qmax_denom := if cfg.format == .q8_0_v1 { 127.0 } else { 7.0 }
	for b := u64(0); b < blk_count; b++ {
		start := int(b * u64(cfg.block_size))
		mut end := start + bsize
		if u64(end) > numel {
			end = int(numel)
		}
		mut absmax := 0.0
		for i := start; i < end; i++ {
			av := math.abs(unsafe { flat[i] })
			if av > absmax {
				absmax = av
			}
		}
		s32 := f32(math.max(absmax / qmax_denom, cfg.min_scale))
		validate_f32_scale(s32) or {
			unsafe { blk_buf.free() }
			buf.destroy()
			return err
		}
		s64 := f64(s32)
		write_u32_le(mut blk_buf, 0, mbits.f32_bits(s32))
		if cfg.format == .q8_0_v1 {
			for j in 0 .. bsize {
				idx := start + j
				qv := if idx < end {
					u8(quantize_pack_q8(unsafe { flat[idx] }, s64, cfg.rounding))
				} else {
					u8(0)
				}
				blk_buf[4 + j] = qv
			}
		} else {
			half := bsize / 2
			for j in 0 .. half {
				i0 := start + 2 * j
				i1 := i0 + 1
				n0 := if i0 < end {
					quantize_pack_q4_nibble(unsafe { flat[i0] }, s64, cfg.rounding)
				} else {
					u8(8)
				}
				n1 := if i1 < end {
					quantize_pack_q4_nibble(unsafe { flat[i1] }, s64, cfg.rounding)
				} else {
					u8(8)
				}
				blk_buf[4 + j] = (n0 & 0x0f) | ((n1 & 0x0f) << 4)
			}
		}
		crc = bits.crc32c_update(crc, blk_buf)
		boff := b * blk_bytes
		for k in 0 .. int(blk_bytes) {
			unsafe {
				b_ptr[boff + u64(k)] = blk_buf[k]
			}
		}
	}
	unsafe { blk_buf.free() }
	checksum := bits.crc32c_finalize(crc)
	return PackedWeights{
		buf:         buf
		has_buf:     true
		fmt:         cfg.format
		ver:         pack_format_version
		blk_size:    cfg.block_size
		blk_count:   blk_count
		shp:         shp
		payload_len: payload_len
		checksum:    checksum
		valid:       true
	}
}

fn fill_pack_flat_f64(f_ptr &f64, v tensor.TensorView[f64], shp tensor.Shape) ! {
	mut dst := unsafe { f_ptr }
	mut coords := []i64{len: shp.rank()}
	defer {
		unsafe { coords.free() }
	}
	mut idx := 0
	for {
		val := view_at_coords_f64(v, coords)!
		if !math.is_finite(val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input in pack_f64')
		}
		unsafe {
			dst[idx] = val
		}
		idx++
		if !c_order_advance_i64(shp, mut coords) {
			break
		}
	}
}

fn fill_pack_flat_f32(f_ptr &f64, v tensor.TensorView[f32], shp tensor.Shape) ! {
	mut dst := unsafe { f_ptr }
	mut coords := []i64{len: shp.rank()}
	defer {
		unsafe { coords.free() }
	}
	mut idx := 0
	for {
		val := f64(view_at_coords_f32(v, coords)!)
		if !math.is_finite(val) {
			return errors.new_literal(err_nan_or_inf, .invalid_input, 'non-finite input in pack_f32')
		}
		unsafe {
			dst[idx] = val
		}
		idx++
		if !c_order_advance_i64(shp, mut coords) {
			break
		}
	}
}

fn pack_with_flat_buf_f64(mut flat_buf memory.Buffer[f64], v tensor.TensorView[f64], shp tensor.Shape, cfg PackConfig) !PackedWeights {
	f_addr := flat_buf.address() or { return translate_lower_error(err) }
	f_ptr := unsafe { &f64(voidptr(f_addr)) }
	fill_pack_flat_f64(f_ptr, v, shp)!
	return pack_from_flat_f64_ptr(f_ptr, shp, cfg)
}

fn pack_with_flat_buf_f32(mut flat_buf memory.Buffer[f64], v tensor.TensorView[f32], shp tensor.Shape, cfg PackConfig) !PackedWeights {
	f_addr := flat_buf.address() or { return translate_lower_error(err) }
	f_ptr := unsafe { &f64(voidptr(f_addr)) }
	fill_pack_flat_f32(f_ptr, v, shp)!
	return pack_from_flat_f64_ptr(f_ptr, shp, cfg)
}

// pack_f64 quantizes and packs a CPU TensorView[f64] into blockwise PackedWeights.
pub fn pack_f64(v tensor.TensorView[f64], cfg PackConfig) !PackedWeights {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU view unsupported')
	}
	cfg.validate()!
	shp := v.shape()
	n := shp.numel()
	n_u := check_scratch_cap(n, u64(sizeof(f64)))!
	if n == 0 {
		return pack_from_flat_f64_ptr(unsafe { &f64(nil) }, shp, cfg)
	}
	mut flat_buf := memory.buffer[f64](int(n_u)) or { return translate_lower_error(err) }
	defer {
		flat_buf.destroy()
	}
	return pack_with_flat_buf_f64(mut flat_buf, v, shp, cfg)
}

// pack_f32 quantizes and packs a CPU TensorView[f32] into blockwise PackedWeights.
pub fn pack_f32(v tensor.TensorView[f32], cfg PackConfig) !PackedWeights {
	if !v.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized tensor view')
	}
	if !v.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU view unsupported')
	}
	cfg.validate()!
	shp := v.shape()
	n := shp.numel()
	n_u := check_scratch_cap(n, u64(sizeof(f64)))!
	if n == 0 {
		return pack_from_flat_f64_ptr(unsafe { &f64(nil) }, shp, cfg)
	}
	mut flat_buf := memory.buffer[f64](int(n_u)) or { return translate_lower_error(err) }
	defer {
		flat_buf.destroy()
	}
	return pack_with_flat_buf_f32(mut flat_buf, v, shp, cfg)
}

// pack_quantized packs a validated QuantizedTensor into blockwise PackedWeights.
pub fn pack_quantized(q &QuantizedTensor, cfg PackConfig) !PackedWeights {
	if !q.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized quantized tensor')
	}
	cfg.validate()!
	mut deq := q.dequantize_f64()!
	defer {
		deq.destroy()
	}
	dv := deq.as_view() or { return translate_lower_error(err) }
	return pack_f64(dv, cfg)
}

// decode_packed validates magic, version, format, shape, block scales, canonical tail padding,
// and CRC32C checksum, returning owned PackedWeights.
pub fn decode_packed(raw []u8) !PackedWeights {
	// (1) Header < 16 or bad magic -> err_corrupt_format
	if raw.len < 16 {
		return errors.new_literal(err_corrupt_format, .corrupt, 'packed header truncated')
	}
	if raw[0] != pack_magic[0] || raw[1] != pack_magic[1] || raw[2] != pack_magic[2]
		|| raw[3] != pack_magic[3] {
		return errors.new_literal(err_corrupt_format, .corrupt, 'invalid packed magic')
	}
	// (2) Unknown version or format -> err_unsupported_format
	ver := read_u16_le(raw, 4)
	if ver != pack_format_version {
		return errors.new_literal(err_unsupported_format, .unsupported, 'unsupported packed format version')
	}
	fmt_raw := read_u16_le(raw, 6)
	fmt := match fmt_raw {
		1 { PackFormat.q8_0_v1 }
		2 { PackFormat.q4_0_v1 }
		else {
			return errors.new_literal(err_unsupported_format, .unsupported, 'unsupported packed format')
		}
	}
	// (3) Invalid block_size / rank / dims / shape / exact total length mismatch -> err_corrupt_format (or err_overflow)
	blk_size := read_u32_le(raw, 8)
	if blk_size < min_block_size || blk_size > max_block_size {
		return errors.new_literal(err_corrupt_format, .corrupt, 'corrupt block_size')
	}
	if fmt == .q4_0_v1 && (blk_size % 2) != 0 {
		return errors.new_literal(err_corrupt_format, .corrupt, 'odd block_size for q4_0_v1')
	}
	rank_u32 := read_u32_le(raw, 12)
	if rank_u32 > u32(tensor.max_rank) {
		return errors.new_literal(err_corrupt_format, .corrupt, 'rank exceeds max_rank')
	}
	rank := int(rank_u32)
	hdr_len := pack_header_bytes(rank)
	if u64(raw.len) < hdr_len + u64(4) {
		return errors.new_literal(err_corrupt_format, .corrupt, 'packed dims or trailer truncated')
	}
	mut dims := []i64{len: rank}
	defer {
		unsafe { dims.free() }
	}
	for i in 0 .. rank {
		dims[i] = i64(read_u64_le(raw, 16 + i * 8))
	}
	shp := tensor.new_shape_i64(dims) or {
		code := errors.code_of(err)
		errors.destroy_error(err)
		if code == tensor.err_overflow {
			return errors.new_literal(err_overflow, .invalid_input, 'shape product overflow')
		}
		return errors.new_literal(err_corrupt_format, .corrupt, 'corrupt shape dimensions')
	}
	numel := shp.numel()
	blk_count := pack_block_count(numel, blk_size)
	blk_bytes := pack_block_byte_size(fmt, blk_size)
	if blk_count > 0 && blk_bytes > (u64(max_int) / blk_count) {
		return errors.new_literal(err_overflow, .invalid_input, 'packed payload size overflow')
	}
	payload_len := blk_count * blk_bytes
	expected_len := hdr_len + payload_len + u64(4)
	if u64(raw.len) != expected_len {
		return errors.new_literal(err_corrupt_format, .corrupt, 'packed length mismatch')
	}
	// (4) CRC32C mismatch -> err_corrupt_format
	crc_off := int(hdr_len + payload_len)
	stored_crc := read_u32_le(raw, crc_off)
	computed_crc := bits.crc32c(raw[..crc_off])
	if computed_crc != stored_crc {
		return errors.new_literal(err_corrupt_format, .corrupt, 'packed CRC32C mismatch')
	}
	// (5) Per-block scale validation -> err_invalid_scale
	// (6) Non-canonical tail padding -> err_corrupt_format
	payload_off := int(hdr_len)
	for b := u64(0); b < blk_count; b++ {
		boff := payload_off + int(b * blk_bytes)
		s32 := mbits.f32_from_bits(read_u32_le(raw, boff))
		validate_f32_scale(s32)!
		if fmt == .q8_0_v1 {
			base_elem := b * u64(blk_size)
			valid_lanes := if numel - base_elem < u64(blk_size) {
				int(numel - base_elem)
			} else {
				int(blk_size)
			}
			for j := 0; j < valid_lanes; j++ {
				if raw[boff + 4 + j] == 0x80 {
					return errors.new_literal(err_corrupt_format, .corrupt, 'q8_0 active lane -128 outside symmetric [-127, 127]')
				}
			}
		}
	}
	if blk_count > 0 {
		rem := numel % u64(blk_size)
		if rem != 0 {
			last_off := payload_off + int((blk_count - u64(1)) * blk_bytes)
			if fmt == .q8_0_v1 {
				for j := int(rem); j < int(blk_size); j++ {
					if raw[last_off + 4 + j] != 0 {
						return errors.new_literal(err_corrupt_format, .corrupt, 'non-canonical q8_0 tail padding')
					}
				}
			} else {
				for j := int(rem); j < int(blk_size); j++ {
					byte_val := raw[last_off + 4 + j / 2]
					nib := if (j & 1) == 0 { byte_val & 0x0f } else { (byte_val >> 4) & 0x0f }
					if nib != 8 {
						return errors.new_literal(err_corrupt_format, .corrupt, 'non-canonical q4_0 tail padding')
					}
				}
			}
		}
	}
	mut buf := memory.Buffer[u8]{}
	mut has_buf := false
	mut ok := false
	defer {
		if !ok && has_buf {
			buf.destroy()
		}
	}
	if payload_len > 0 {
		buf = memory.buffer[u8](int(payload_len)) or { return translate_lower_error(err) }
		has_buf = true
		for i in 0 .. int(payload_len) {
			buf.set(i, raw[payload_off + i]) or { return translate_lower_error(err) }
		}
	}
	ok = true
	return PackedWeights{
		buf:         buf
		has_buf:     has_buf
		fmt:         fmt
		ver:         ver
		blk_size:    blk_size
		blk_count:   blk_count
		shp:         shp
		payload_len: payload_len
		checksum:    stored_crc
		valid:       true
	}
}

// destroy releases owned packed weight storage idempotently under -gc none.
pub fn (mut pw PackedWeights) destroy() {
	if pw.has_buf {
		pw.buf.destroy()
	}
	pw = PackedWeights{}
}

// is_valid reports whether pw holds validated packed weights.
pub fn (pw &PackedWeights) is_valid() bool {
	return pw.valid && pw.shp.is_valid()
}

// format returns the PackFormat (.unset if invalid).
pub fn (pw &PackedWeights) format() PackFormat {
	return if pw.valid { pw.fmt } else { .unset }
}

// format_version returns the wire format version (0 if invalid).
pub fn (pw &PackedWeights) format_version() u16 {
	return if pw.valid { pw.ver } else { 0 }
}

// block_size returns the elements per block (0 if invalid).
pub fn (pw &PackedWeights) block_size() u32 {
	return if pw.valid { pw.blk_size } else { 0 }
}

// block_count returns the number of encoded blocks (0 if invalid).
pub fn (pw &PackedWeights) block_count() u64 {
	return if pw.valid { pw.blk_count } else { 0 }
}

// shape returns the logical Shape of pw.
pub fn (pw &PackedWeights) shape() tensor.Shape {
	return if pw.valid { pw.shp } else { tensor.Shape{} }
}

// numel returns the logical element count of pw.
pub fn (pw &PackedWeights) numel() u64 {
	return if pw.valid { pw.shp.numel() } else { 0 }
}

// payload_bytes returns the raw block payload byte count (excluding header and CRC trailer).
pub fn (pw &PackedWeights) payload_bytes() u64 {
	return if pw.valid { pw.payload_len } else { 0 }
}

// crc32c returns the Castagnoli CRC32C checksum over the canonical encoded header and payload.
pub fn (pw &PackedWeights) crc32c() u32 {
	return if pw.valid { pw.checksum } else { 0 }
}

// encoded_size_bytes returns the exact byte length of the full versioned wire representation.
pub fn (pw &PackedWeights) encoded_size_bytes() !u64 {
	if !pw.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights')
	}
	return pack_header_bytes(pw.shp.rank()) + pw.payload_len + u64(4)
}

// block_scale returns the positive finite f32 scale stored in block_idx losslessly widened to f64
// (avoids V 0.5.3 narrow-scalar Result memdup vlang/v#33658).
pub fn (pw &PackedWeights) block_scale(block_idx u64) !f64 {
	if !pw.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights')
	}
	if block_idx >= pw.blk_count {
		return errors.new_literal(err_out_of_bounds, .invalid_input, 'block_idx out of bounds')
	}
	blk_bytes := pack_block_byte_size(pw.fmt, pw.blk_size)
	boff := int(block_idx * blk_bytes)
	bits_u32 := buf_read_u32_le(&pw.buf, boff)!
	return f64(mbits.f32_from_bits(bits_u32))
}

fn (pw &PackedWeights) decode_elem_f64(flat_idx u64) !f64 {
	bidx := flat_idx / u64(pw.blk_size)
	lane := int(flat_idx % u64(pw.blk_size))
	blk_bytes := pack_block_byte_size(pw.fmt, pw.blk_size)
	boff := int(bidx * blk_bytes)
	s64 := f64(mbits.f32_from_bits(buf_read_u32_le(&pw.buf, boff)!))
	if pw.fmt == .q8_0_v1 {
		b := pw.buf.at(boff + 4 + lane) or { return translate_lower_error(err) }
		return f64(i8(b)) * s64
	}
	byte_val := pw.buf.at(boff + 4 + lane / 2) or { return translate_lower_error(err) }
	nib := if (lane & 1) == 0 { byte_val & 0x0f } else { (byte_val >> 4) & 0x0f }
	q := i32(nib) - 8
	return f64(q) * s64
}

// unpack_into_f64 dequantizes all blocks into dst (error-atomic on mismatch/invalidity).
pub fn (pw &PackedWeights) unpack_into_f64(mut dst tensor.TensorMutView[f64]) ! {
	if !pw.is_valid() || !dst.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights or destination')
	}
	if !dst.device().is_cpu() {
		return errors.new_literal(err_invalid_policy, .unsupported, 'non-CPU destination unsupported')
	}
	if !pw.shp.equals(dst.shape()) {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'destination shape mismatch')
	}
	n := pw.numel()
	if n == 0 {
		return
	}
	mut coords := []i64{len: pw.shp.rank()}
	defer {
		unsafe { coords.free() }
	}
	mut flat := u64(0)
	for {
		val := pw.decode_elem_f64(flat)!
		mut_view_set_coords_f64(mut dst, coords, val)!
		flat++
		if !c_order_advance_i64(pw.shp, mut coords) {
			break
		}
	}
}

// unpack_f64 allocates a contiguous row-major Tensor[f64] containing unpacked values of pw.
pub fn (pw &PackedWeights) unpack_f64() !tensor.Tensor[f64] {
	if !pw.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights')
	}
	mut t := tensor.zeros[f64](pw.shp, .row_major) or { return translate_lower_error(err) }
	mut ok := false
	defer {
		if !ok {
			t.destroy()
		}
	}
	mut mv := t.as_mut_view() or { return translate_lower_error(err) }
	pw.unpack_into_f64(mut mv)!
	ok = true
	return t
}

// encode_into serializes pw into caller-provided dst without heap allocation, returning bytes written.
pub fn (pw &PackedWeights) encode_into(mut dst []u8) !int {
	if !pw.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights')
	}
	total := pw.encoded_size_bytes()!
	if u64(dst.len) < total {
		return errors.new_literal(err_shape_mismatch, .invalid_input, 'destination buffer too small for encoded packed weights')
	}
	rank := pw.shp.rank()
	hdr_len := int(pack_header_bytes(rank))
	dst[0] = pack_magic[0]
	dst[1] = pack_magic[1]
	dst[2] = pack_magic[2]
	dst[3] = pack_magic[3]
	write_u16_le(mut dst, 4, pw.ver)
	write_u16_le(mut dst, 6, u16(pw.fmt))
	write_u32_le(mut dst, 8, pw.blk_size)
	write_u32_le(mut dst, 12, u32(rank))
	for i in 0 .. rank {
		d := pw.shp.dim(i) or { return translate_lower_error(err) }
		write_u64_le(mut dst, 16 + i * 8, u64(d))
	}
	if pw.has_buf && pw.payload_len > 0 {
		for i in 0 .. int(pw.payload_len) {
			dst[hdr_len + i] = pw.buf.at(i) or { return translate_lower_error(err) }
		}
	}
	crc_off := hdr_len + int(pw.payload_len)
	write_u32_le(mut dst, crc_off, pw.checksum)
	return int(total)
}

// encode_bytes serializes pw into a newly owned memory.Buffer[u8] with header and CRC32C trailer.
pub fn (pw &PackedWeights) encode_bytes() !memory.Buffer[u8] {
	if !pw.is_valid() {
		return errors.new_literal(err_uninitialized, .invalid_input, 'uninitialized packed weights')
	}
	total := pw.encoded_size_bytes()!
	if total > u64(max_int) {
		return errors.new_literal(err_limit_exceeded, .limit_exceeded, 'encoded size exceeds max_int')
	}
	mut out := memory.buffer[u8](int(total)) or { return translate_lower_error(err) }
	rank := pw.shp.rank()
	hdr_len := int(pack_header_bytes(rank))
	mut hdr := []u8{len: hdr_len}
	hdr[0] = pack_magic[0]
	hdr[1] = pack_magic[1]
	hdr[2] = pack_magic[2]
	hdr[3] = pack_magic[3]
	write_u16_le(mut hdr, 4, pw.ver)
	write_u16_le(mut hdr, 6, u16(pw.fmt))
	write_u32_le(mut hdr, 8, pw.blk_size)
	write_u32_le(mut hdr, 12, u32(rank))
	for i in 0 .. rank {
		d := pw.shp.dim(i) or {
			unsafe { hdr.free() }
			out.destroy()
			return translate_lower_error(err)
		}
		write_u64_le(mut hdr, 16 + i * 8, u64(d))
	}
	o_addr := out.address() or {
		unsafe { hdr.free() }
		out.destroy()
		return translate_lower_error(err)
	}
	o_ptr := unsafe { &u8(voidptr(o_addr)) }
	for i in 0 .. hdr_len {
		unsafe {
			o_ptr[i] = hdr[i]
		}
	}
	unsafe { hdr.free() }
	if pw.has_buf && pw.payload_len > 0 {
		p_addr := pw.buf.address() or {
			out.destroy()
			return translate_lower_error(err)
		}
		p_ptr := unsafe { &u8(voidptr(p_addr)) }
		for i := u64(0); i < pw.payload_len; i++ {
			unsafe {
				o_ptr[u64(hdr_len) + i] = p_ptr[i]
			}
		}
	}
	crc_off := u64(hdr_len) + pw.payload_len
	unsafe {
		o_ptr[crc_off] = u8(pw.checksum & 0xff)
		o_ptr[crc_off + 1] = u8((pw.checksum >> 8) & 0xff)
		o_ptr[crc_off + 2] = u8((pw.checksum >> 16) & 0xff)
		o_ptr[crc_off + 3] = u8((pw.checksum >> 24) & 0xff)
	}
	return out
}
