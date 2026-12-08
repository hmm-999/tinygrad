#include <aie2pintrin.h>

// Convert 32 unsigned bytes exactly. Each integer is inserted into the low
// significand bits of 2^23, whose FP32 unit in the last place is one.
static inline v32bfloat16 byte_factors(v32uint8 bytes) {
  v32int16 low = (v32int16)unpack(bytes);
  v32int16 high = broadcast_to_v32int16((short)0x4b00);
  v32accfloat biased = (v32accfloat)concat(shuffle(low, high, T16_2x32_lo), shuffle(low, high, T16_2x32_hi));
  v16float bias = broadcast_to_v16float(8388608.0f);
  return to_v32bfloat16(sub(biased, (v32accfloat)concat(bias, bias)));
}

enum class Q4KActivation { Scalar, FP32, BF16 };
static inline Q4KActivation q4k_activation_format(const float *x, const unsigned char *tile) {
  // Admit zero and magnitudes in [2^-24, 2^24) for x and [2^-32, 2^32)
  // for the BF16 row factors. The unsigned group factors and nibbles add at
  // most 12 magnitude bits. These bounds leave normal FP32 exponent headroom
  // for both the product and the smaller BF16 residual cross-products.
  unsigned active_bits = 0;
  for (unsigned i = 0; i < 256; ++i) {
    unsigned bits = __builtin_bit_cast(unsigned, x[i]) & 0x7fffffff;
    active_bits |= bits;
    if (bits && (bits < 0x33800000 || bits >= 0x4b800000)) return Q4KActivation::Scalar;
  }
  for (unsigned i = 0; i < 64; ++i) {
    unsigned bits = ((const unsigned short *)(tile + 4608))[i] & 0x7fff;
    if (bits && (bits < 0x2f80 || bits >= 0x4f80)) return Q4KActivation::Scalar;
  }
  return active_bits & 0xffff ? Q4KActivation::FP32 : Q4KActivation::BF16;
}

template <bool bf16_activation>
static inline v32accfloat q4k_vector_step(float x, v32uint8 codes, v32bfloat16 scale_hi, v32bfloat16 scale_lo,
                                           v32accfloat offset, v32accfloat sum) {
  v32bfloat16 q = byte_factors(codes);
  v32accfloat scaled = add(mul_elem_32(scale_lo, q), mul_elem_32(scale_hi, q));
  v32float weight = (v32float)add(scaled, offset);
  if constexpr (bf16_activation) {
    // x is already exactly BF16. The FP32 emulation's six cross-products
    // involving remainders of x are all zero. Keep the same sum order.
    v32bfloat16 a = (v32bfloat16)broadcast_to_v32int16((short)(__builtin_bit_cast(unsigned, x) >> 16));
    v32bfloat16 hi = to_v32bfloat16((v32accfloat)weight);
    v32accfloat rest = sub((v32accfloat)weight, ups(hi));
    v32bfloat16 mid = to_v32bfloat16(rest);
    v32bfloat16 lo = to_v32bfloat16(sub(rest, ups(mid)));
    v32accfloat product = add(add(mul_elem_32(a, lo), mul_elem_32(a, mid)), mul_elem_32(a, hi));
    return add(sum, product);
  }
  v16float a = broadcast_to_v16float(x);
  return add(sum, mul_elem_32_accuracy_safe(concat(a, a), weight, 0));
}

template <bool bf16_activation>
static inline void q4k_vector_chunk(const float *x, const unsigned char *tile, float *out) {
  v32bfloat16 s = *(const v32bfloat16 *)(tile + 4608);
  v32bfloat16 m = *(const v32bfloat16 *)(tile + 4672);
  v32accfloat sum = (v32accfloat)*(const v32float *)out;
  for (unsigned group = 0; group < 8; ++group) {
    v32accfloat scale = mul_elem_32(s, byte_factors(*(const v32uint8 *)(tile + group * 32)));
    v32accfloat offset = mul_elem_32(m, byte_factors(*(const v32uint8 *)(tile + 256 + group * 32)));
    // A product of two eight-bit significands fits in two BF16 terms exactly.
    v32bfloat16 scale_hi = to_v32bfloat16(scale);
    v32bfloat16 scale_lo = to_v32bfloat16(sub(scale, ups(scale_hi)));
    const v64uint4 *pairs = (const v64uint4 *)(tile + 512 + group * 512);
    for (unsigned i = 0; i < 32; i += 2) {
      // 32 packed bytes hold all 32 row codes for each of two consecutive features.
      v64uint8 codes = unpack(pairs[i / 2]);
      sum = q4k_vector_step<bf16_activation>(x[group * 32 + i], extract_v32uint8(codes, 0), scale_hi, scale_lo, offset, sum);
      sum = q4k_vector_step<bf16_activation>(x[group * 32 + i + 1], extract_v32uint8(codes, 1), scale_hi, scale_lo, offset, sum);
    }
  }
  *(v32float *)out = (v32float)sum;
}

extern "C" void q4k_accumulate(const float *activation, const unsigned char *tile, float *out, unsigned chunk) {
  const float *x = activation + chunk * 256;
  switch (q4k_activation_format(x, tile)) {
    case Q4KActivation::BF16: q4k_vector_chunk<true>(x, tile, out); break;
    case Q4KActivation::FP32: q4k_vector_chunk<false>(x, tile, out); break;
    case Q4KActivation::Scalar: q4k_accumulate_scalar(activation, tile, out, chunk); break;
  }
}
