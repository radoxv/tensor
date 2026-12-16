#ifndef RADOXV_TENSOR_QUANTIZED_DOT_I8_SIMD_H
#define RADOXV_TENSOR_QUANTIZED_DOT_I8_SIMD_H

#include <stdint.h>

#if !defined(__TINYC__) && !defined(_MSC_VER) && !defined(_M_ARM64EC) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#define TENSOR_QUANTIZED_HAVE_X86_64_SIMD 1
#include <immintrin.h>
#if defined(__MINGW32__) && !defined(__clang__)
#define TENSOR_QUANTIZED_AVX2_ATTR __attribute__((noinline, target("avx2"), force_align_arg_pointer))
#else
#define TENSOR_QUANTIZED_AVX2_ATTR __attribute__((noinline, target("avx2")))
#endif
#else
#define TENSOR_QUANTIZED_HAVE_X86_64_SIMD 0
#endif

#if TENSOR_QUANTIZED_HAVE_X86_64_SIMD

/*
 * Exact widening i8 x i8 -> i64 dot product using AVX2 vpmaddwd.
 * Processes blocks of at most 65536 elements into two 256-bit i32 accumulators
 * (max lane magnitude <= 2049 * 32768 = 67,141,632 << INT32_MAX) and widens
 * every lane to int64_t on block flush (0 signed i32 overflow UB).
 */
static TENSOR_QUANTIZED_AVX2_ATTR
int64_t tensor_quantized_dot_i8_avx2(const int8_t *a, const int8_t *b, uint64_t n) {
	if (n == 0ull || !a || !b) {
		return 0;
	}
	int64_t total = 0;
	uint64_t i = 0ull;
	while (i < n) {
		uint64_t rem = n - i;
		uint64_t blk = rem < 65536ull ? rem : 65536ull;
		uint64_t end = i + blk;
		__m256i acc0 = _mm256_setzero_si256();
		__m256i acc1 = _mm256_setzero_si256();
		while (end - i >= 32ull) {
			__m128i a0_8 = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
			__m128i b0_8 = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
			__m128i a1_8 = _mm_loadu_si128((const __m128i *)(const void *)(a + i + 16));
			__m128i b1_8 = _mm_loadu_si128((const __m128i *)(const void *)(b + i + 16));
			__m256i a0_16 = _mm256_cvtepi8_epi16(a0_8);
			__m256i b0_16 = _mm256_cvtepi8_epi16(b0_8);
			__m256i a1_16 = _mm256_cvtepi8_epi16(a1_8);
			__m256i b1_16 = _mm256_cvtepi8_epi16(b1_8);
			acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(a0_16, b0_16));
			acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(a1_16, b1_16));
			i += 32ull;
		}
		if (end - i >= 16ull) {
			__m128i a0_8 = _mm_loadu_si128((const __m128i *)(const void *)(a + i));
			__m128i b0_8 = _mm_loadu_si128((const __m128i *)(const void *)(b + i));
			acc0 = _mm256_add_epi32(
				acc0,
				_mm256_madd_epi16(_mm256_cvtepi8_epi16(a0_8), _mm256_cvtepi8_epi16(b0_8))
			);
			i += 16ull;
		}
		__m256i acc = _mm256_add_epi32(acc0, acc1);
		int32_t lanes[8];
		_mm256_storeu_si256((__m256i *)(void *)lanes, acc);
		total += (int64_t)lanes[0] + (int64_t)lanes[1] + (int64_t)lanes[2] + (int64_t)lanes[3]
			+ (int64_t)lanes[4] + (int64_t)lanes[5] + (int64_t)lanes[6] + (int64_t)lanes[7];
		int32_t tail = 0;
		while (i < end) {
			tail += (int32_t)a[i] * (int32_t)b[i];
			i++;
		}
		total += (int64_t)tail;
	}
	_mm256_zeroupper();
	return total;
}

#else

static int64_t tensor_quantized_dot_i8_avx2(const int8_t *a, const int8_t *b, uint64_t n) {
	if (n == 0ull || !a || !b) {
		return 0;
	}
	int64_t total = 0;
	uint64_t i = 0ull;
	while (i < n) {
		uint64_t rem = n - i;
		uint64_t blk = rem < 65536ull ? rem : 65536ull;
		uint64_t end = i + blk;
		int32_t s = 0;
		for (; i < end; i++) {
			s += (int32_t)a[i] * (int32_t)b[i];
		}
		total += (int64_t)s;
	}
	return total;
}

#endif

#endif
