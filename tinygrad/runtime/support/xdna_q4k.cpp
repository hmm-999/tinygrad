// One on-disk FLM Q4_K tile holds 32 output rows and 256 input columns.
// The 8 groups share BF16 superblock coefficients. The minimum coefficient
// already includes its sign in this format.
static inline float read_bf16(const unsigned char *p) {
  unsigned bits = ((unsigned)p[0] << 16) | ((unsigned)p[1] << 24);
  return __builtin_bit_cast(float, bits);
}

extern "C" void q4k_reset(float *out) {
  for (unsigned row = 0; row < 32; ++row) out[row] = 0.0f;
}

extern "C" void q4k_accumulate(const float *activation, const unsigned char *tile, float *out, unsigned chunk) {
  const float *x = activation + chunk * 256;
  for (unsigned row = 0; row < 32; ++row) {
    float s = read_bf16(tile + 4608 + row * 2);
    float m = read_bf16(tile + 4672 + row * 2);
    float sum = out[row];
    for (unsigned group = 0; group < 8; ++group) {
      float scale = s * (float)tile[group * 32 + row];
      float offset = m * (float)tile[256 + group * 32 + row];
      float weights[16];
      for (unsigned q = 0; q < 16; ++q) weights[q] = scale * (float)q + offset;
      const unsigned char *codes = tile + 512 + group * 32 * 16 + row / 2;
      for (unsigned i = 0; i < 32; ++i) {
        unsigned q = (codes[i * 16] >> ((row & 1) * 4)) & 15;
        sum += x[group * 32 + i] * weights[q];
      }
    }
    out[row] = sum;
  }
}
