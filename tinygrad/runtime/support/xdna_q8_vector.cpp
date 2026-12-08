#include <aie2pintrin.h>

// Form 2^23 + (code + 128) with the biased integer in the mantissa,
// then subtract 2^23 + 128. All signed byte codes are exact in BF16.
static inline v32bfloat16 signed_codes(v32int8 codes) {
  v32int16 low = unpack(codes) + broadcast_to_v32int16((short)128);
  v32int16 high = broadcast_to_v32int16((short)0x4b00);
  v32accfloat biased = (v32accfloat)concat(shuffle(low, high, T16_2x32_lo), shuffle(low, high, T16_2x32_hi));
  v16float bias = broadcast_to_v16float(8388736.0f);
  return to_v32bfloat16(sub(biased, (v32accfloat)concat(bias, bias)));
}

extern "C" void q8_accumulate(const float *activation, const unsigned char *tile, float *out, unsigned chunk) {
  const float *x = activation + chunk * 256;
  // Retain exponent headroom for BF16 residuals in FP32 product emulation.
  // The scalar path also handles subnormals, NaNs and infinities.
  for (unsigned i = 0; i < 256; ++i) {
    unsigned a = __builtin_bit_cast(unsigned, x[i]) & 0x7fffffff;
    unsigned s = ((const unsigned short *)tile)[i] & 0x7fff;
    if ((a && (a < 0x33800000 || a >= 0x4b800000)) || (s && (s < 0x2f80 || s >= 0x4f80))) {
      q8_accumulate_scalar(activation, tile, out, chunk);
      return;
    }
  }
  v32accfloat sum = (v32accfloat)*(const v32float *)out;
  const v32int8 *codes = (const v32int8 *)(tile + 512);
  for (unsigned group = 0; group < 8; ++group) {
    v32bfloat16 scale = ((const v32bfloat16 *)tile)[group];
    for (unsigned col = group*32; col < (group+1)*32; ++col) {
      v32float weight = (v32float)mul_elem_32(scale, signed_codes(codes[col]));
      v16float a = broadcast_to_v16float(x[col]);
      sum = add(sum, mul_elem_32_accuracy_safe(concat(a, a), weight, 0));
    }
  }
  *(v32float *)out = (v32float)sum;
}
